"""Exercise the switch in memory, without opening a socket or starting a worker."""
from email.message import Message
import http.client
from io import BytesIO
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import switch

QWEN = switch.TARGETS['qwen4'].alias
INKLING = switch.TARGETS['inkling'].alias


def response(*chunks, content_type='text/event-stream; charset=utf-8', status=200, length=None):
    """Parse a wire-format fixture so read1() and Content-Length behave as in production."""
    if length is None:
        framing = 'Transfer-Encoding: chunked'
        data = b''.join(b'%x\r\n' % len(part) + part + b'\r\n' for part in chunks) + b'0\r\n\r\n'
    else:
        framing = f'Content-Length: {length}'
        data = b''.join(chunks)
    headers = f'HTTP/1.1 {status} Test\r\nContent-Type: {content_type}\r\n{framing}\r\n\r\n'
    sock = Mock()
    sock.makefile.return_value = BytesIO(headers.encode() + data)
    result = http.client.HTTPResponse(sock)
    result.begin()
    return result


class SwitchRecovery(unittest.TestCase):
    def setUp(self):
        self.router = switch.Switch(16384, 'balanced', project='workspace')
        self.router.pending = threading.BoundedSemaphore(1)
        self.workers = []
        self.on_ready = None

        def launch(model, ctx, profile, **options):
            worker = Mock(model=model, ctx=ctx, port=49000, cache={})
            worker.ready.side_effect = self.on_ready
            worker.proc.poll.return_value = None
            worker.check.return_value = True
            self.workers.append(worker)
            return worker

        for target, replacement in [('switch.Worker', launch), ('switch.http.HTTPConnection', Mock())]:
            guard = patch(target, replacement)
            guard.start()
            self.addCleanup(guard.stop)
        self.upstream = switch.http.HTTPConnection.return_value

    def request(self, *, path=switch.CHAT, projects=(), **overrides):
        body = json.dumps(dict({'model': QWEN, 'messages': []}, **overrides)).encode()
        h = switch.Handler.__new__(switch.Handler)
        h.server = SimpleNamespace(server_port=8080, switch=self.router)
        h.path, h.rfile, h.wfile = path, BytesIO(body), BytesIO()
        h.headers = Message()
        h.headers['Host'] = 'localhost:8080'
        h.headers['Content-Length'] = str(len(body))
        for project in projects:
            h.headers['X-Q4-Project'] = project
        h.send_response, h.send_header, h.end_headers = Mock(), Mock(), Mock()
        h.disconnected = Mock(return_value=False)
        return h

    def post(self, h, status=200):
        h.do_POST()
        if status is None:
            h.send_response.assert_not_called()
        else:
            h.send_response.assert_called_once_with(status)
            self.assertTrue(h.close_connection)
        self.assertFalse(self.router.lock.locked())
        self.assertTrue(self.router.pending.acquire(blocking=False))
        self.router.pending.release()

    def jump_clock(self, delta=120):
        # Change only the previous sample, so later observations see a
        # single jump even when the handler and the reaper both check it.
        self.router.clock_offset -= delta
        self.router.reap()

    def warm(self):
        with self.router.reserve(QWEN, lambda: False) as worker:
            return worker

    def test_idle_wake_retires_worker_once_and_reloads_on_demand(self):
        old = self.warm()
        self.jump_clock(1)
        self.assertIs(old, self.router.worker)
        self.jump_clock()
        self.jump_clock(0)
        old.close.assert_called_once()
        self.assertIsNone(self.router.worker)
        self.assertEqual(self.router.stats()['wake_resets'], 1)
        self.assertEqual(self.router.starts, 1)
        self.assertIsNot(old, self.warm())
        self.assertEqual(self.router.starts, 2)

    def test_wake_during_generation_defers_retirement_until_lock_released(self):
        with self.router.reserve(QWEN, lambda: False) as old:
            self.jump_clock()
            self.assertTrue(self.router.stale)
            self.jump_clock(0)
            old.close.assert_not_called()
        self.assertIsNot(old, self.warm())
        old.close.assert_called_once()
        self.assertFalse(self.router.stale)
        self.assertEqual(self.router.stats()['wake_resets'], 1)

    def test_failed_wake_cleanup_blocks_second_worker_until_reaped(self):
        old = self.warm()
        old.close.side_effect = [RuntimeError('still alive'), RuntimeError('still alive'), None]
        with patch('sys.stderr'):
            self.jump_clock()
        self.assertTrue(self.router.stale)
        self.post(self.request(model=INKLING), 503)
        self.assertEqual(self.workers, [old])
        self.assertIs(old, self.router.worker)
        self.jump_clock(0)
        self.assertIsNone(self.router.worker)
        self.assertFalse(self.router.stale)
        self.assertIsNot(old, self.warm())

    def test_wake_during_startup_aborts_launch_before_connect(self):
        def waking(cancelled):
            self.jump_clock()
            self.assertTrue(cancelled())
            raise switch.Cancelled()

        self.on_ready = waking
        self.post(self.request(), 503)
        self.upstream.connect.assert_not_called()
        self.workers[0].close.assert_called_once()
        self.assertIsNone(self.router.worker)

    def test_wake_during_identity_check_does_not_send_prompt(self):
        old = self.warm()
        old.check.side_effect = lambda: self.jump_clock() or True
        self.upstream.getresponse.side_effect = AssertionError('submitted to stale worker')
        self.post(self.request(), 503)
        self.upstream.request.assert_not_called()
        self.assertIsNot(old, self.warm())
        old.close.assert_called_once()

    def test_post_body_straddling_wake_cannot_start_a_worker(self):
        h = self.request()
        body = h.rfile

        def delayed_read(size):
            self.jump_clock()
            return body.read(size)

        h.rfile = Mock()
        h.rfile.read.side_effect = delayed_read
        self.post(h, 503)
        self.assertEqual((self.router.cancelled, self.router.starts), (1, 0))
        self.upstream.connect.assert_not_called()

    def test_queued_post_is_cancelled_across_wake_and_only_a_fresh_post_restarts(self):
        old = self.warm()
        queued = self.request(model=INKLING)
        waiting = threading.Event()
        queued.disconnected.side_effect = lambda: waiting.set() or False
        with self.router.lock:
            waiter = threading.Thread(target=queued.do_POST, daemon=True)
            waiter.start()
            self.assertTrue(waiting.wait(2), 'request never waited on the busy worker')
            self.jump_clock()
        waiter.join(2)
        self.assertFalse(waiter.is_alive())
        queued.send_response.assert_called_once_with(503)
        self.upstream.connect.assert_not_called()
        self.router.reap()
        old.close.assert_called_once()
        self.assertEqual((self.router.starts, self.router.cancelled, self.router.completed), (1, 1, 0))
        self.upstream.getresponse.return_value = response(b'{}', content_type='application/json')
        self.post(self.request())
        self.assertEqual((self.router.starts, self.router.completed, self.router.wakes), (2, 1, 1))
        self.upstream.request.assert_called_once()

    def test_first_fresh_post_after_wake_can_arrive_before_reaper(self):
        old = self.warm()
        self.router.clock_offset -= 120
        self.upstream.getresponse.return_value = response(b'{}', content_type='application/json')
        self.post(self.request())
        self.router.reap()
        old.close.assert_called_once()
        old.check.assert_not_called()
        self.assertEqual((self.router.starts, self.router.completed, self.router.wakes), (2, 1, 1))
        self.assertIs(self.router.worker, self.workers[1])

    def test_scope_stable_across_followups_and_distinct_across_projects_and_sessions(self):
        def scoped(project='repo', salt='session-1', path=switch.CHAT, **extra):
            self.upstream.getresponse.return_value = response(b'{}', content_type='application/json')
            self.post(self.request(path=path, projects=[project], cache_salt=salt, **extra))
            method, endpoint, raw, headers = self.upstream.request.call_args.args
            self.assertEqual((method, endpoint), ('POST', path))
            self.assertNotIn('X-Q4-Project', headers)
            payload = json.loads(raw)
            self.assertEqual(payload['messages'], extra.get('messages', []))
            self.assertRegex(payload['cache_salt'], r'^[0-9a-f]{64}$')
            return payload['cache_salt']

        first = scoped()
        self.assertEqual(first, scoped(messages=[{'role': 'user', 'content': '続き'}], max_tokens=4))
        self.assertEqual(first, scoped(path=switch.COUNT))
        scopes = [first, scoped(project='other'), scoped(salt='session-2'), scoped(model=INKLING),
                  scoped(reasoning_effort='high'), scoped(thinking_token_budget=128)]
        self.router.project = 'another workspace'
        scopes.append(scoped())
        self.assertEqual(len(set(scopes)), len(scopes))

    def test_cache_scope_includes_runtime_variants(self):
        salts = []
        for options in ({}, {'kv_format': 'int8'}, {'thinking_budget': 0}, {'inkling_trial_sha256': 'a'*64}):
            payload = {'model': INKLING}
            switch.scope_request(payload, 'workspace', 'repo', options)
            salts.append(payload['cache_salt'])
        self.assertEqual(len(set(salts)), len(salts))

    def test_invalid_scope_rejected_before_reservation(self):
        for fields in (dict(projects=['one', 'two']), dict(projects=['a'*513]),
                       dict(cache_salt=''), dict(cache_salt=1), dict(cache_salt='b'*4097)):
            with self.subTest(fields=list(fields)):
                self.post(self.request(**fields), 400)
        self.assertFalse(self.workers)
        self.upstream.connect.assert_not_called()

    def test_split_done_and_crlf_forwarded_exactly(self):
        parts = [b'data: {"value":"', b'x'*200, b'"}\r\n\r\nda', b'ta: [DO', b'NE]\r\n\r', b'\n']
        self.upstream.getresponse.return_value = response(*parts)
        h = self.request(stream=True)
        self.post(h)
        h.send_header.assert_any_call('Cache-Control', 'no-store')
        h.send_header.assert_any_call('X-Accel-Buffering', 'no')
        self.assertEqual(h.wfile.getvalue(), b''.join(parts))
        self.assertEqual((self.router.completed, self.router.errors), (1, 0))
        self.upstream.close.assert_called_once()

    def test_incomplete_stream_never_counts_success_or_appends_error_to_partial_answer(self):
        prefix = b'data: {"choices":[]}\n\n'
        for i, suffix in enumerate((b'', b'data: [DO', b'data: [DONE]', b': debug data: [DONE]\n\n'), 1):
            with self.subTest(suffix=suffix):
                chunks = [prefix, suffix] if suffix else [prefix]
                self.upstream.getresponse.return_value = response(*chunks)
                h = self.request(stream=True)
                self.post(h)
                self.assertEqual(h.wfile.getvalue(), prefix + suffix)
                self.assertEqual((self.router.completed, self.router.errors), (0, i))
                self.assertIsNone(self.router.worker)
                self.workers[-1].close.assert_called_once()
                self.assertEqual(self.upstream.request.call_count, i)

    def test_short_content_length_recycles_worker_and_next_request_succeeds(self):
        self.upstream.getresponse.side_effect = [response(b'{"x":', length=7, content_type='application/json'),
                                                response(b'{}', length=2, content_type='application/json')]
        first = self.request()
        self.post(first)
        self.assertEqual(first.wfile.getvalue(), b'{"x":')
        self.workers[0].close.assert_called_once()
        second = self.request()
        self.post(second)
        self.assertEqual(second.wfile.getvalue(), b'{}')
        self.assertEqual((self.router.starts, self.router.completed, self.router.errors), (2, 1, 1))
        self.assertEqual(self.upstream.request.call_count, 2)

    def test_lost_upstream_before_headers_is_not_retried(self):
        self.upstream.getresponse.side_effect = http.client.RemoteDisconnected('guard exited')
        h = self.request()
        self.post(h, 503)
        self.assertEqual(json.loads(h.wfile.getvalue())['error']['type'], 'server_error')
        self.upstream.request.assert_called_once()
        self.upstream.close.assert_called_once()
        self.workers[0].close.assert_called_once()
        self.assertIsNone(self.router.worker)
        self.assertEqual((self.router.errors, self.router.cancelled), (1, 0))

    def test_failed_identity_check_releases_pinned_connection_without_post(self):
        old = self.warm()
        old.check.side_effect = RuntimeError('model server instance changed')
        self.post(self.request(), 503)
        self.upstream.connect.assert_called_once()
        self.upstream.request.assert_not_called()
        self.upstream.close.assert_called_once()
        old.close.assert_called_once()
        self.assertIsNone(self.router.worker)

    def test_client_disconnect_during_stream_is_cancellation_and_preserves_worker(self):
        old = self.warm()
        h = self.request(stream=True)

        def broken_pipe(chunk):
            h.disconnected.return_value = True
            raise BrokenPipeError()

        self.upstream.getresponse.return_value = response(b'data: {}\n\n', b'data: [DONE]\n\n')
        h.wfile = Mock()
        h.wfile.write.side_effect = broken_pipe
        self.post(h)
        self.assertEqual((self.router.cancelled, self.router.completed, self.router.errors), (1, 0, 0))
        self.upstream.close.assert_called_once()
        self.assertIs(old, self.warm())
        old.close.assert_not_called()

    def test_body_read_timeout_releases_only_pending_slot(self):
        h = self.request()
        h.rfile = Mock()
        h.rfile.read.side_effect = TimeoutError()
        self.post(h, None)
        self.assertTrue(h.close_connection)
        self.assertEqual(self.router.cancelled, 1)
        self.assertFalse(self.workers)


class WorkerStatus(unittest.TestCase):
    def setUp(self):
        with patch('switch.ephemeral_port', return_value=49152), patch('switch.subprocess.Popen'):
            self.worker = switch.Worker(QWEN, 16384, 'balanced', cache_dir='/private/cache', disk_gib=8)
        self.worker.members = Mock(return_value={50, 51})
        self.state = dict(ready=True, instance=dict(id='server', pid=51, model=switch.TARGETS['qwen4'].repo),
                          maximum_context_tokens=16384, disk=dict(persistent=True, damage=0, path='/private/cache'),
                          streamed_experts=dict(experts=10240, staging_bytes=293601280),
                          streamed_table=dict(table_bytes=11520258048))
        guard = patch('switch.read_local', side_effect=lambda port, path: self.state if path == '/status'
                      else {'data': [{'id': QWEN}]})
        guard.start()
        self.addCleanup(guard.stop)
        self.assertTrue(self.worker.check())

    def test_reused_worker_revalidates_full_expert_store_engram_and_context(self):
        for key, invalid in [('streamed_experts', dict(experts=10239, staging_bytes=293601280)),
                             ('streamed_experts', dict(experts=10240, staging_bytes=0)),
                             ('streamed_experts', ['malformed']),
                             ('streamed_table', dict(table_bytes=0)),
                             ('streamed_table', ['malformed']),
                             ('maximum_context_tokens', 8192)]:
            with self.subTest(invalid=invalid), patch.dict(self.state, {key: invalid}):
                with self.assertRaises((RuntimeError, ValueError)):
                    self.worker.check()

    def test_persistent_cache_must_remain_available_and_hide_private_paths(self):
        self.assertTrue(self.worker.cache['persistent'])
        self.assertNotIn('path', self.worker.cache)
        for disk in ({}, {'persistent': False}, ['malformed']):
            with self.subTest(disk=disk), patch.dict(self.state, disk=disk):
                with self.assertRaises(RuntimeError):
                    self.worker.check()


if __name__ == '__main__':
    unittest.main()
