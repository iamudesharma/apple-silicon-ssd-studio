"""Q4_TEST_OPENCODE_MOCK=1 enables two ephemeral loopback listeners and no models."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import switch

QWEN = switch.TARGETS['qwen4'].alias
INKLING = switch.TARGETS['inkling'].alias
PARTIAL = b'data: {"choices":[{"delta":{"content":"part"}}]}\n\n'


class Fixture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        server = self.server
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        text = request['messages'][0]['content']
        server.seen.append(text)
        if text == 'prefill':
            # No headers until the proxy cancels the pending request.
            self.connection.settimeout(5)
            server.entered.set()
            try:
                if not self.connection.recv(1):
                    server.cancelled.set()
            except ConnectionResetError:
                server.cancelled.set()
            return
        if text == 'hold':
            server.entered.set()
            if not server.resume.wait(5):
                raise TimeoutError('request gate never opened')
        if text == 'crash':
            return  # EOF before headers
        self.send_response(200)
        if text == 'truncated':
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            self.wfile.write(PARTIAL)
            return
        data = json.dumps([request['model'], text]).encode()
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@unittest.skipUnless(os.environ.get('Q4_TEST_OPENCODE_MOCK') == '1', 'opt-in loopback HTTP')
class SwitchSockets(unittest.TestCase):
    def serve(self, handler):
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        server.handle_error = lambda *_: self.failures.append(sys.exc_info()[1])
        thread = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
        thread.start()

        def stop():
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())

        self.addCleanup(stop)
        return server

    def setUp(self):
        self.failures, self.lifecycle = [], []
        self.addCleanup(lambda: self.assertEqual(self.failures, []))
        self.engine = self.serve(Fixture)
        self.engine.seen = []
        self.engine.entered = threading.Event()
        self.engine.cancelled = threading.Event()
        self.engine.resume = threading.Event()

        def launch(model, ctx, profile):
            self.lifecycle.append(('start', model))
            return SimpleNamespace(model=model, ctx=ctx, port=self.engine.server_port,
                                   proc=SimpleNamespace(pid=1, poll=lambda: None), pid=2,
                                   ready=lambda cancelled: None, check=lambda: True,
                                   close=lambda: self.lifecycle.append(('stop', model)))

        guard = patch.object(switch, 'Worker', launch)
        guard.start()
        self.addCleanup(guard.stop)
        self.proxy = self.serve(switch.Handler)
        self.router = self.proxy.switch = switch.Switch(16384, 'balanced')
        self.addCleanup(self.finish)

    def finish(self):
        self.engine.resume.set()
        self.router.stopped = True
        self.assertTrue(self.router.lock.acquire(timeout=3))
        try:
            self.router.close()
        finally:
            self.router.lock.release()
        self.assertIsNone(self.router.worker)
        self.assertEqual(self.lifecycle[1::2], [('stop', name) for _, name in self.lifecycle[::2]])

    def submit(self, text, model=QWEN):
        client = HTTPConnection('127.0.0.1', self.proxy.server_port, timeout=5)
        data = dict(model=model, messages=[dict(role='user', content=text)], stream=text == 'truncated')
        client.request('POST', switch.CHAT, json.dumps(data), {'Content-Type': 'application/json'})
        return client

    def read(self, client):
        try:
            with client.getresponse() as response:
                return response.status, response.read()
        finally:
            client.close()

    def call(self, text, model=QWEN):
        status, data = self.read(self.submit(text, model))
        return status, json.loads(data)

    def blocked(self, text):
        client = self.submit(text)
        self.addCleanup(client.close)
        self.assertTrue(self.engine.entered.wait(2), 'worker did not receive the request')
        return client

    def test_disconnect_during_prefill_closes_upstream_and_releases_worker(self):
        self.blocked('prefill').close()
        self.assertTrue(self.engine.cancelled.wait(2), 'proxy failed to cancel prefill')
        self.assertEqual(self.call('next'), (200, [QWEN, 'next']))
        self.assertEqual((self.router.starts, self.router.cancelled, self.router.errors), (1, 1, 0))
        self.assertEqual(self.engine.seen, ['prefill', 'next'])

    def test_release_prefill_probe_exercises_actual_eight_slot_queue(self):
        import reliability
        def observe():
            self.assertTrue(self.engine.entered.wait(2))
            return dict(active_requests=[dict(phase='prefill',prompt_processed=10,
                                               prompt_tokens=100,generated_tokens=0)])
        record={}
        reliability.abort_prefill(f'http://127.0.0.1:{self.proxy.server_port}',QWEN,'prefill',observe,record)
        self.assertEqual(record['overflow_status'],429)
        self.assertTrue(self.engine.cancelled.wait(2))
        self.assertEqual(self.call('next'),(200,[QWEN,'next']))
        self.assertEqual(self.engine.seen,['prefill','next'])

    def test_concurrent_queue_overflow_and_model_turnover_without_fifo_assumptions(self):
        self.router.pending = threading.BoundedSemaphore(4)
        first = self.blocked('hold')
        with ThreadPoolExecutor(max_workers=6) as clients:
            pending = {clients.submit(self.call, str(i), INKLING): str(i) for i in range(6)}
            try:
                # One active generation plus any three waiters. The other
                # three must be rejected before the active worker is released.
                for _ in range(3):
                    rejected = next(as_completed(pending, timeout=3))
                    self.assertEqual(rejected.result()[0], 429)
                    del pending[rejected]
                self.assertEqual(self.engine.seen, ['hold'])
            finally:
                self.engine.resume.set()
            self.assertEqual(self.read(first)[0], 200)
            for future, text in pending.items():
                self.assertEqual(future.result(timeout=3), (200, [INKLING, text]))
        self.assertCountEqual(self.engine.seen, ['hold', *pending.values()])
        self.assertEqual(self.lifecycle, [('start', QWEN), ('stop', QWEN), ('start', INKLING)])

    def test_worker_eof_before_and_after_headers_never_replays_prompt(self):
        self.assertEqual(self.call('crash')[0], 503)
        self.assertEqual(self.read(self.submit('truncated')), (200, PARTIAL))
        self.assertEqual(self.call('recovered'), (200, [QWEN, 'recovered']))
        self.assertEqual(self.engine.seen, ['crash', 'truncated', 'recovered'])
        self.assertEqual((self.router.errors, self.router.starts), (2, 3))

    def test_shutdown_cancels_prefill_and_finishes_connected_client(self):
        client = self.blocked('prefill')
        self.router.stopped = True
        self.assertTrue(self.engine.cancelled.wait(2))
        self.assertEqual(self.read(client)[0], 503)
        self.assertEqual(self.router.cancelled, 1)


if __name__ == '__main__':
    unittest.main()
