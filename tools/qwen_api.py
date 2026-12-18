"""Qwen-only OpenAI Chat Completions on this Mac and, optionally, trusted Wi-Fi."""
import argparse
import base64
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from ipaddress import IPv4Address, IPv4Interface, IPv4Network
import os
from pathlib import Path
import re
import secrets
import selectors
import signal
import stat
import subprocess
import sys
import threading

import switch


MODEL = switch.TARGETS['qwen4'].alias
CONTEXT = 204800
KEY_FILE = Path.home()/'.config'/'qwen4-m1'/'wifi.key'


def api_key(create=False):
    if create:
        KEY_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not KEY_FILE.parent.exists():
        raise ValueError('Start ./run.sh --wifi once to create the Wi-Fi key.')
    info = KEY_FILE.parent.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) & 0o077):
        raise ValueError(f'Expected a private directory owned by you (0700): {KEY_FILE.parent}')
    if create:
        try:
            fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, 'w', encoding='ascii') as out:
                out.write(secrets.token_hex(32)+'\n')
    try:
        fd = os.open(KEY_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        raise ValueError('Start ./run.sh --wifi once to create the Wi-Fi key.') from None
    with os.fdopen(fd, 'rb') as src:
        info = os.fstat(src.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) & 0o077):
            raise ValueError(f'Expected a private key file owned by you (0600): {KEY_FILE}')
        key = src.read(66)
    if not re.fullmatch(rb'[0-9a-f]{64}\n', key):
        raise ValueError(f'Invalid key file: {KEY_FILE}')
    return key[:-1].decode('ascii')


def wifi_interface():
    # Never fall back to a wildcard listener, a VPN, or the default route.
    ports = subprocess.check_output(
        ['/usr/sbin/networksetup', '-listallhardwareports'], text=True, timeout=10)
    match = re.search(r'^Hardware Port: (?:Wi-Fi|AirPort)\s*\nDevice: (en[0-9]+)\s*$',
                      ports, re.M)
    if not match:
        raise ValueError('No macOS Wi-Fi interface found. Use ./run.sh --local for local access.')
    details = subprocess.check_output(['/sbin/ifconfig', match[1]], text=True, timeout=5)
    if 'status: active' in details:
        for addr, mask in re.findall(r'^\s*inet ([0-9.]+) netmask (0x[0-9a-fA-F]+)', details, re.M):
            interface = IPv4Interface(f'{addr}/{IPv4Address(int(mask,16))}')
            if any(interface.network.subnet_of(IPv4Network(block)) for block in
                   ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')):
                return interface
    raise ValueError('Connect to trusted Wi-Fi with a private IPv4 address or use ./run.sh --local.')


class WifiServer(ThreadingHTTPServer):
    """Limit connections before reading headers, in addition to the shared model queue."""
    def __init__(self, interface, port, key, handler=None):
        self.subnet = interface.network
        self.key = key
        self.connections = threading.BoundedSemaphore(16)
        super().__init__((str(interface.ip), port), handler or WifiHandler)

    def verify_request(self, request, client_address):
        return IPv4Address(client_address[0]) in self.subnet

    def process_request(self, request, client_address):
        if not self.connections.acquire(blocking=False):
            return self.shutdown_request(request)
        try:
            super().process_request(request, client_address)
        except Exception:
            self.connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()


class WifiAccess:
    """Authenticate each request on the dedicated, subnet-restricted listener."""
    browser = False

    def wifi_allowed(self):
        return ((self.command=='GET' and self.path=='/v1/models') or
                (self.command=='POST' and self.path in (switch.CHAT,switch.COUNT)))

    def local(self):
        host = self.server.server_address[0]
        if self.server.server_port != 80:
            host += f':{self.server.server_port}'
        origins = self.headers.get_all('Origin', [])
        return (self.headers.get_all('Host', []) == [host] and
                (not origins or origins == ['http://'+host]))

    def authorize(self):
        if not self.local():
            self.error(403, 'Use the Wi-Fi IP address and port from the launcher')
            return False
        fields = self.headers.get_all('Authorization', [])
        scheme, _, value = fields[0].partition(' ') if len(fields)==1 else ('', '', '')
        browser = self.browser and scheme.lower()=='basic'
        expected = self.server.key
        if browser:
            expected = base64.b64encode(('studio:'+expected).encode('ascii')).decode('ascii')
        if ((not browser and scheme.lower()!='bearer') or not value.isascii() or
                not secrets.compare_digest(value, expected)):
            # Challenge only an interactive page load. API clients use Bearer.
            self.challenge = self.browser and self.command=='GET' and self.path=='/'
            self.error(401, 'A valid Wi-Fi bearer key is required')
            return False
        # Browsers send cached Basic credentials automatically, even on cross-site
        # requests. Require a positive same-origin check on every mutation.
        if browser and self.command!='GET' and 'Origin' not in self.headers:
            self.error(403, 'Studio needs a same-origin browser request')
            return False
        if not self.wifi_allowed():
            self.error(404, 'Unknown path')
            return False
        return True

    def handle_expect_100(self):
        return self.authorize() and super().handle_expect_100()

    def parse_request(self):
        return super().parse_request() and self.authorize()

    def end_headers(self):
        if getattr(self, 'challenge', False):
            self.send_header('WWW-Authenticate', 'Basic realm="Local Studio"')
        super().end_headers()

    def log_message(self, *args):
        # Never log credentials, invalid request lines or URL parameters.
        pass


class WifiHandler(WifiAccess, switch.Handler):
    pass


def serve(router, servers):
    """Both addresses dispatch through the same worker, admission queue and lock."""
    with selectors.DefaultSelector() as selector:
        for server in servers:
            server.switch = router
            server.timeout = .25
            selector.register(server, selectors.EVENT_READ, server)
        while not router.stopped:
            for event, _ in selector.select(.25):
                if not router.stopped:
                    event.data.handle_request()
            router.reap()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--wifi', action='store_true', help='also allow same-subnet HTTP with a bearer key')
    modes.add_argument('--print-key', action='store_true', help='print the existing Wi-Fi key and exit')
    args = parser.parse_args()
    if args.print_key:
        print(api_key())
        return

    port, router = switch.configure(['--qwen4-ctx', str(CONTEXT), '--qwen4-metal-mib', '7680',
                                     '--memory-profile', 'balanced'])
    router.ctx = CONTEXT
    router.contexts = {MODEL: CONTEXT}
    router.options = {MODEL: router.options[MODEL]}

    def stop(signum, frame):
        router.stopped = True

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)

    with ExitStack() as stack:
        servers = [stack.enter_context(ThreadingHTTPServer((switch.HOST, port), switch.Handler))]
        if args.wifi:
            interface = wifi_interface()
            servers.append(stack.enter_context(WifiServer(interface, port, api_key(create=True))))
        print(f'{MODEL} | {CONTEXT:,} total tokens | Balanced | loads on first request', flush=True)
        print(f'Mac       http://{switch.HOST}:{port}/v1', flush=True)
        if args.wifi:
            print(f'Wi-Fi     http://{interface.ip}:{port}/v1  (clients on {interface.network})')
            print('Trusted Wi-Fi only. HTTP is unencrypted. Show the key with ./run.sh key in another terminal.')
        print('Press Control-C to stop.', flush=True)
        try:
            serve(router, servers)
        finally:
            router.stopped = True
            with router.lock:
                router.close()


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f'Qwen API: {exc}')
