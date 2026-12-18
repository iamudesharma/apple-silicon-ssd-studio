"""Loopback OpenAI endpoint for one guarded model at a time."""
from contextlib import contextmanager, suppress
import argparse
import hashlib
import http.client as http
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time

from budgets import LauncherParser, PROFILES
from peer_models import TARGETS, safe_context

HOST = '127.0.0.1'
MODELS = {target.alias: key for key, target in TARGETS.items()}
CHAT = '/v1/chat/completions'
COUNT = CHAT+'/count_tokens'
LAUNCHER = Path(__file__).resolve().with_name('run_peer.py')


def scope_request(payload, project, client_project, options):
    """Bind existing client salts to the project, target and runtime variant."""
    salt=payload.get('cache_salt','')
    if (not isinstance(salt,str) or ('cache_salt' in payload and not salt)
            or len(client_project)>512 or len(salt)>4096):
        raise ValueError('invalid project or cache salt')
    identity=['q4m1-prefix-v1', project, client_project, payload['model'], salt,
              options.get('inkling_trial_sha256'), options.get('kv_format','bf16'),
              options.get('thinking_budget'), payload.get('reasoning_effort'),
              payload.get('thinking_token_budget'),options.get('verify_rows','auto')]
    payload['cache_salt']=hashlib.sha256(json.dumps(identity,separators=(',',':')).encode()).hexdigest()


class Cancelled(Exception):
    pass


def family(pid):
    from peer_bench import family as descendants
    return descendants(pid)


def ephemeral_port():
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


def read_local(port, path):
    # No environment proxy, redirects, or client-supplied authority.
    conn = http.HTTPConnection(HOST, port, timeout=2)
    try:
        conn.request('GET', path)
        with conn.getresponse() as response:
            if response.status != 200:
                raise OSError(f'upstream status {response.status}')
            return json.load(response)
    finally:
        conn.close()


def group_exists(group):
    try:
        os.killpg(group, 0)
        return True
    except ProcessLookupError:
        return False


class Worker:
    def __init__(self, model, ctx, profile, *, metal_mib=None, kv_format=None, thinking_budget=None,
                 inkling_trial_sha256=None, cache_dir=None, disk_gib=None, memory_mib=None, verify_rows=None):
        self.model = model
        self.ctx = ctx
        self.port = ephemeral_port()
        self.pid = None
        self.instance = None
        self.persistent = cache_dir is not None
        self.inkling_trial_sha256 = inkling_trial_sha256
        cmd = [
            sys.executable, str(LAUNCHER), '--model', MODELS[model], '--ctx', str(ctx),
        ]
        if memory_mib is not None:
            cmd.extend(['--memory-mib',str(memory_mib)])
            if profile=='automatic':
                cmd.extend(['--memory-profile','automatic'])
        else:
            cmd.extend(['--memory-profile',profile])
        cmd.extend(['--port',str(self.port)])
        if cache_dir:
            cmd.extend(['--persistent-cache','--cache-dir',str(cache_dir),'--disk-gib',str(disk_gib)])
        if verify_rows:
            cmd.extend(['--verify-rows',verify_rows])
        if metal_mib is not None:
            cmd.extend(['--metal-mib', str(metal_mib)])
        if kv_format is not None:
            cmd.extend(['--kv-format', kv_format])
        if thinking_budget is not None:
            cmd.extend(['--thinking-budget', str(thinking_budget)])
        if inkling_trial_sha256:
            cmd.extend(['--inkling-trial-sha256', inkling_trial_sha256])
        self.proc = subprocess.Popen(cmd, start_new_session=True)
        self.groups = {self.proc.pid}
        self.cache = {}

    def members(self):
        if self.proc.poll() is not None:
            return set()
        pids = family(self.proc.pid)
        # run_peer owns a second private session for the native server.
        for pid in pids:
            with suppress(ProcessLookupError):
                if os.getsid(pid) == pid:
                    self.groups.add(pid)
        return pids

    def check(self):
        if not self.members():
            from budgets import available_mib, pressure_high
            from run_peer import launch_floor
            from types import SimpleNamespace
            minimum=launch_floor(SimpleNamespace(model=MODELS[self.model],ctx=self.ctx,
                                                  inkling_trial_sha256=self.inkling_trial_sha256))
            free=available_mib()
            if (free or 0)<minimum or pressure_high():
                raise RuntimeError(f'Worker stopped. {self.model} needs normal memory pressure and '
                                   f'{minimum} MiB available at startup. Current estimate {free} MiB')
            raise RuntimeError('Guarded model server exited. Check the launcher log before retrying')
        status = read_local(self.port, '/status')
        instance = status.get('instance') if isinstance(status, dict) else None
        # A new listener can appear between the first process sample and GET.
        if (not isinstance(instance, dict) or type(instance.get('pid')) is not int or
                instance['pid'] not in self.members() or not instance.get('id')):
            raise RuntimeError('private port does not belong to the selected worker')
        if self.instance and self.instance != instance['id']:
            raise RuntimeError('model server instance changed')
        if not status.get('ready'):
            return False
        disk=status.get('disk',{})
        if not isinstance(disk,dict):
            raise RuntimeError('invalid disk status from model server')
        if self.persistent and disk.get('persistent') is not True:
            raise RuntimeError('persistent prefix cache unavailable. Check disk space and cache ownership')
        self.cache={key:disk.get(key) for key in ('persistent','taken_back','damage','used_bytes','limit_bytes')}
        TARGETS[MODELS[self.model]].check_ready(status, self.ctx)
        if not self.instance:
            names = read_local(self.port, '/v1/models')['data']
            if not isinstance(names,list) or not any(isinstance(row,dict) and row.get('id')==self.model for row in names):
                raise RuntimeError('guarded server has the wrong model')
            self.pid, self.instance = instance['pid'], instance['id']
        return True

    def ready(self, cancelled):
        deadline = time.monotonic()+210
        while time.monotonic() < deadline:
            if cancelled():
                raise Cancelled()
            try:
                if self.check():
                    return
            except (OSError, http.HTTPException):
                pass
            time.sleep(.25)
        raise RuntimeError('guarded model server startup timed out')

    def close(self):
        # Prefer the launcher's cleanup and temporary HOME removal. If it
        # exits abnormally, drain both observed sessions before allowing a swap.
        if self.members():
            self.proc.terminate()
            with suppress(subprocess.TimeoutExpired):
                self.proc.wait(timeout=23)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for group in self.groups:
                with suppress(ProcessLookupError):
                    os.killpg(group, sig)
            deadline = time.monotonic()+3
            while time.monotonic() < deadline:
                if self.proc.poll() is not None and not any(map(group_exists, self.groups)):
                    return
                time.sleep(.05)
        raise RuntimeError('previous worker did not exit, refusing to load a second model')


class Switch:
    def __init__(self, ctx, profile, contexts=None, options=None, project=''):
        self.ctx, self.profile = ctx, profile
        self.contexts = dict.fromkeys(MODELS, ctx)
        self.contexts.update(contexts or {})
        self.options = options or {}
        self.project = project
        self.clock_lock = threading.Lock()
        self.clock_offset = time.time()-time.monotonic()
        self.generation = 0
        self.wakes = 0
        self.stale = False
        self.lock = threading.Lock()
        # Bound memory retained by clients waiting behind a generation.
        self.pending = threading.BoundedSemaphore(8)
        self.stopped = False
        self.worker = None
        self.starts = self.completed = self.cancelled = self.errors = 0

    def stats(self):
        worker = self.worker
        active = worker and worker.proc.poll() is None
        return dict(ready=not self.stopped, proxy_pid=os.getpid(), active_model=worker.model if active else None,
                    launcher_pid=worker.proc.pid if active else None,
                    server_pid=worker.pid if active else None, contexts=self.contexts,
                    context=self.contexts[worker.model] if active else self.ctx,
                    starts=self.starts, completed=self.completed, cancelled=self.cancelled,
                    errors=self.errors, busy=self.lock.locked(), wake_resets=self.wakes,
                    disk=getattr(worker,'cache',{}) if active else {})

    def close(self):
        if self.worker:
            self.worker.close()
            self.worker = None

    def observe_clock(self):
        # mach_absolute_time stops in sleep. A POST can arrive before the
        # next reap, or span a wake while reading its body or waiting in line.
        # Invalidate those requests even if there was no worker to retire.
        with self.clock_lock:
            now = time.time()-time.monotonic()
            if abs(now-self.clock_offset)>60:
                self.generation += 1
                if self.worker:
                    self.stale = True
                    self.wakes += 1
            self.clock_offset = now
            return self.generation

    def reap(self):
        self.observe_clock()
        # The launcher may shut itself down under pressure while idle.
        # Drain its private groups promptly, before their PIDs can be reused.
        if self.lock.acquire(blocking=False):
            try:
                if self.worker and (self.stale or self.worker.proc.poll() is not None):
                    try:
                        self.close()
                    except (RuntimeError,OSError) as error:
                        self.stale=True
                        self.errors+=1
                        print(f'Worker cleanup pending. {error}',file=sys.stderr)
                        return
                if not self.worker:
                    self.stale=False
            finally:
                self.lock.release()

    @contextmanager
    def reserve(self, model, disconnected, generation=None):
        if generation is None:
            generation = self.observe_clock()

        def cancelled():
            return self.stopped or generation != self.observe_clock() or disconnected()

        while not self.lock.acquire(timeout=.1):
            if cancelled():
                raise Cancelled()
        try:
            if cancelled():
                raise Cancelled()
            if self.worker and (self.stale or self.worker.model != model or self.worker.proc.poll() is not None):
                self.close()
            if not self.worker:
                self.stale=False
                if cancelled():
                    raise Cancelled()
                self.worker = Worker(model, self.contexts[model], self.profile,
                                     **self.options.get(model, {}))
                self.starts += 1
                try:
                    self.worker.ready(lambda: self.stale or cancelled())
                    if self.stale or cancelled():
                        raise Cancelled()
                except Exception:
                    self.close()
                    raise
            try:
                yield self.worker
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, http.HTTPException):
                # Never retry a request after submission. A clean worker
                # handles the next request even if the frontend remained up.
                if not disconnected():
                    self.close()
                raise
        finally:
            self.lock.release()


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    disable_nagle_algorithm = True

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def local(self):
        hosts = {'localhost', HOST}
        hosts.update(f'{h}:{self.server.server_port}' for h in ('localhost', HOST))
        origins = self.headers.get_all('Origin', [])
        return (len(self.headers.get_all('Host', [])) == 1 and self.headers['Host'].lower() in hosts
                and (not origins or len(origins) == 1 and origins[0] in {'http://'+h for h in hosts}))

    def reply(self, code, data):
        body = json.dumps(data).encode()
        self.close_connection = True
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Connection', 'close')
        self.end_headers()
        with suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(body)

    def error(self, code, message):
        self.reply(code, {'error': {'message': message, 'type': 'invalid_request_error' if code < 500 else 'server_error'}})

    def do_GET(self):
        if not self.local():
            return self.error(403, 'Loopback clients only')
        switch = self.server.switch
        if self.path == '/v1/models':
            return self.reply(200, dict(object='list', data=[
                dict(id=name, object='model', created=0, owned_by='local', max_model_len=ctx,
                     context_length=ctx) for name, ctx in switch.contexts.items()]))
        if self.path in ('/health', '/status'):
            return self.reply(200, dict(status='ok', **switch.stats()))
        self.error(404, 'Unknown path')

    def disconnected(self):
        try:
            return bool(select.select([self.connection], [], [], 0)[0]) and not self.connection.recv(1, socket.MSG_PEEK)
        except (OSError, ValueError):
            return True

    def relay(self, worker, body):
        # A fresh long prompt can take many minutes to prefill. The disconnect
        # watcher below can still cancel it immediately if the client leaves.
        upstream = http.HTTPConnection(HOST, worker.port, timeout=14400 if worker.ctx>32768 else 600)
        done = threading.Event()
        aborted = threading.Event()
        try:
            # Pin the TCP connection before checking ownership. A port rebind
            # between the check and the POST cannot redirect a prompt.
            upstream.connect()
            upstream.auto_open = 0
            raw = upstream.sock
            if not worker.check():
                raise RuntimeError('model server unavailable')
            self.server.switch.observe_clock()
            if self.server.switch.stale or self.server.switch.stopped or self.disconnected():
                raise Cancelled()

            def cancel_on_disconnect():
                while not done.wait(.1):
                    if self.server.switch.stopped or self.server.switch.stale or self.disconnected():
                        aborted.set()
                        with suppress(OSError):
                            raw.shutdown(socket.SHUT_RDWR)
                        return

            threading.Thread(target=cancel_on_disconnect, daemon=True).start()
            upstream.request('POST', self.path, body, {'Content-Type': 'application/json'})
            with upstream.getresponse() as response:
                content_type = response.getheader('Content-Type', 'application/json')
                self.close_connection = self.started = True
                self.send_response(response.status)
                self.send_header('Content-Type', content_type)
                self.send_header('Cache-Control', 'no-store')
                if isinstance(response.length,int) and response.length>=0:
                    self.send_header('Content-Length',str(response.length))
                if content_type.startswith('text/event-stream'):
                    self.send_header('X-Accel-Buffering','no')
                self.send_header('Connection', 'close')
                self.end_headers()
                tail=b''
                clipped=False
                while chunk := response.read1(64*1024):
                    clipped=clipped or len(tail)+len(chunk)>128
                    tail=(tail+chunk)[-128:]
                    self.wfile.write(chunk)
                    self.wfile.flush()
                if aborted.is_set():
                    raise Cancelled()
                if response.status<400 and content_type.startswith('text/event-stream'):
                    # Require a dispatched event, including the terminating
                    # blank line. A log line ending in the same bytes is not one.
                    event=tail.replace(b'\r\n',b'\n')
                    if not ((not clipped and event==b'data: [DONE]\n\n') or
                            event.endswith(b'\n\ndata: [DONE]\n\n')):
                        raise RuntimeError('worker stream ended before its completion event')
                if isinstance(response.length,int) and response.length>0:
                    raise RuntimeError('incomplete response body')
                if response.status >= 400:
                    self.server.switch.errors += 1
                else:
                    self.server.switch.completed += 1
        except (OSError,http.HTTPException) as error:
            if aborted.is_set():
                raise Cancelled() from error
            raise
        finally:
            done.set()
            upstream.close()

    def do_POST(self):
        if not self.local():
            return self.error(403, 'Loopback clients only')
        if self.path not in (CHAT,COUNT):
            return self.error(404, 'Unknown path')
        generation = self.server.switch.observe_clock()
        pending = self.server.switch.pending
        if not pending.acquire(blocking=False):
            return self.error(429, 'Model queue is full')
        try:
            try:
                self.chat(generation)
            except (TimeoutError,ConnectionError):
                self.server.switch.cancelled+=1
                self.close_connection=True
        finally:
            pending.release()

    def chat(self, generation):
        lengths = self.headers.get_all('Content-Length', [])
        if ('Transfer-Encoding' in self.headers or len(lengths) != 1 or
                not lengths[0].isascii() or not lengths[0].isdigit()):
            return self.error(400, 'A single Content-Length is required')
        if len(lengths[0]) > 9 or int(lengths[0]) > 8*1024*1024:
            return self.error(413, 'Request too large')
        body = self.rfile.read(int(lengths[0]))
        if len(body) != int(lengths[0]):
            return self.error(400, 'Incomplete request body')
        try:
            payload = json.loads(body)
            model = payload.get('model')
        except (ValueError, AttributeError, RecursionError):
            return self.error(400, 'Expected a JSON object')
        # Only accept models advertised by this server, including restricted launchers.
        if not isinstance(model, str) or model not in self.server.switch.contexts:
            return self.error(404, 'Select a chat model from /v1/models. Choose ' +
                              ' or '.join(self.server.switch.contexts))
        switch = self.server.switch
        if not isinstance(payload.get('messages'),list) or (
                'stream' in payload and type(payload['stream']) is not bool):
            return self.error(400,'Expected a messages array and optional boolean stream')
        for key in ('max_tokens', 'max_completion_tokens'):
            n = payload.get(key)
            if n is not None and (type(n)!=int or not 0<n<=switch.contexts[model]):
                return self.error(400, f'{key} must be a positive integer within the model context')
        projects=self.headers.get_all('X-Q4-Project',[])
        if len(projects)>1:
            return self.error(400,'ambiguous project')
        try:
            scope_request(payload,switch.project,projects[0] if projects else '',switch.options.get(model,{}))
            body=json.dumps(payload,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
        except (ValueError,RecursionError):
            return self.error(400,'invalid request encoding, project or cache salt')
        del payload
        self.started = False
        try:
            with switch.reserve(model, self.disconnected, generation) as worker:
                self.relay(worker, body)
        except Cancelled:
            switch.cancelled += 1
            self.close_connection=True
            if not self.started and not self.disconnected():
                self.error(503,'Request interrupted while the local worker was resetting')
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, http.HTTPException) as error:
            self.close_connection=True
            if self.disconnected():
                switch.cancelled += 1
                return
            if switch.stopped:
                switch.cancelled += 1
                if not self.started:
                    self.error(503,'Local server is shutting down')
                return
            switch.errors += 1
            if not self.started:
                self.error(503, str(error))


def configure(argv=None):
    p = LauncherParser(description=__doc__)
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--ctx', type=int, default=16384, help='shared default context (16384)')
    for key in TARGETS:
        p.add_argument(f'--{key}-ctx', type=int, help=f'override --ctx for {key} only')
        p.add_argument(f'--{key}-metal-mib', type=int, help=f'override Metal MiB for {key} only')
    p.add_argument('--inkling-kv-format', choices=('bf16', 'int8'), help='default bf16')
    p.add_argument('--inkling-trial-sha256',help='optional verified Inkling single-chunk prefill build')
    p.add_argument('--inkling-thinking-budget',type=int,
                   help='optional Inkling reasoning token cap, use 0 for the answer-only OpenCode setting')
    p.add_argument('--memory-profile', choices=PROFILES)
    p.add_argument('--memory-mib',type=int)
    p.add_argument('--config',type=Path)
    p.set_defaults(cache_mib=None,metal_mib=None)
    p.add_argument('--persistent-cache',action='store_true')
    p.add_argument('--verify-rows',choices=('auto','all'),default='auto',
                   help='use all for fixed-width comparison tests')
    p.add_argument('--cache-dir',type=Path)
    p.add_argument('--disk-gib',type=int,default=None,help='shared persistent quota, default 8 GiB')
    p.add_argument('--project',default=str(Path.cwd()),help='prefix isolation namespace, defaults to startup directory')
    args = p.parse_args(argv)
    if not 1 <= args.port <= 65535:
        p.error('--port must be 1..65535')
    if not args.persistent_cache and (args.cache_dir or args.disk_gib is not None):
        p.error('cache directory and disk quota require --persistent-cache')
    if args.disk_gib is not None and not 1<=args.disk_gib<=64:
        p.error('disk quota must be 1..64 GiB')
    if not args.project.strip():
        p.error('choose a nonempty project label')
    contexts, options = {}, {}
    for name, key in MODELS.items():
        ctx = getattr(args, key+'_ctx')
        size = getattr(args, key+'_metal_mib')
        if size is None:
            size=args.metal_mib
        if ctx is not None:
            contexts[name] = ctx
        if size is not None:
            if not 1 <= size <= 11000:
                p.error(f'--{key}-metal-mib must be 1..11000')
            options[name] = dict(metal_mib=size)
    if not all(128 <= n <= 204800 for n in (args.ctx, *contexts.values())):
        p.error('contexts must be 128..204800')
    if args.inkling_kv_format:
        options.setdefault(TARGETS['inkling'].alias, {})['kv_format'] = args.inkling_kv_format
    if args.inkling_trial_sha256 is not None:
        if not re.fullmatch(r'[0-9a-f]{64}',args.inkling_trial_sha256):
            p.error('provide the full lowercase Inkling trial SHA-256')
        options.setdefault(TARGETS['inkling'].alias, {})['inkling_trial_sha256'] = args.inkling_trial_sha256
    if args.inkling_thinking_budget is not None:
        if not 0 <= args.inkling_thinking_budget < (args.inkling_ctx or args.ctx):
            p.error('Inkling thinking budget must be nonnegative and below its context limit')
        options.setdefault(TARGETS['inkling'].alias, {})['thinking_budget'] = args.inkling_thinking_budget
    if args.memory_mib<=1024:
        p.error('leave more than 1024 MiB for the model worker')
    for name,key in MODELS.items():
        opts=options.get(name,{})
        if contexts.get(name,args.ctx)>safe_context(key,opts.get('kv_format','bf16'),opts.get('inkling_trial_sha256')):
            p.error(f'{key} window exceeds tested settings. See docs/switching.md for KV and context options')
        if args.persistent_cache:
            from prepare_peer import BASE
            options.setdefault(name,{}).update(cache_dir=(args.cache_dir or BASE/'prefix-cache').expanduser().absolute(),
                                               disk_gib=args.disk_gib or 8)
        if args.verify_rows!='auto':
            options.setdefault(name,{})['verify_rows']=args.verify_rows
        if args.memory_profile=='automatic' and args.requested_memory_mib is not None:
            options.setdefault(name,{})['memory_mib']=args.requested_memory_mib
        elif args.resolved_memory_profile=='custom' or args.memory_profile not in ('automatic',args.resolved_memory_profile):
            options.setdefault(name,{})['memory_mib']=args.memory_mib
    return args.port, Switch(args.ctx, args.memory_profile, contexts, options,args.project)


def main():
    port, switch = configure()
    def stop(signum, frame):
        switch.stopped = True
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    with ThreadingHTTPServer((HOST, port), Handler) as server:
        server.switch = switch
        server.timeout = .25
        print(f'Local model switch at http://{HOST}:{port}/v1', file=sys.stderr)
        try:
            while not switch.stopped:
                server.handle_request()
                switch.reap()
        finally:
            switch.stopped = True
            with switch.lock:
                switch.close()


if __name__ == '__main__':
    main()
