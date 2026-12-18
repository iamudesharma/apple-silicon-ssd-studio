"""Offline model routing, shutdown, and HTTP relay tests. All workers are fake."""
from email.message import Message
from io import BytesIO
import json
from pathlib import Path
import signal
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, call, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import switch

QWEN, INKLING = 'qwen4-35b-a3b', 'inkling-2-mini'


class Routing(unittest.TestCase):
    def setUp(self):
        self.router = switch.Switch(16384, 'balanced')
        self.events = []

    def worker(self, model, ctx, profile):
        self.assertTrue(self.router.lock.locked())
        self.assertEqual((ctx, profile), (16384, 'balanced'))
        self.events.append(('start', model))
        worker = Mock(model=model)
        worker.proc.poll.return_value = None
        worker.close.side_effect = lambda: self.events.append(('exit', model))
        return worker

    def use(self, model):
        with self.router.reserve(model, lambda: False) as worker:
            self.assertTrue(self.router.stats()['busy'])
            self.assertEqual(worker.model, model)
            return worker

    def test_reuse_and_shutdown_order(self):
        with patch.object(switch, 'Worker', self.worker):
            first = self.use(QWEN)
            self.assertIs(first, self.use(QWEN))
            self.use(INKLING)
            self.use(QWEN)
            self.router.close()
        self.assertEqual(self.events, [(action, name) for name in (QWEN, INKLING, QWEN)
                                       for action in ('start', 'exit')])
        self.assertEqual(self.router.stats()['starts'], 3)
        self.assertIsNone(self.router.stats()['active_model'])

    def test_per_model_settings_go_only_to_selected_worker(self):
        port, self.router = switch.configure(['--qwen4-ctx', '204800', '--inkling-ctx', '65536',
                                            '--qwen4-metal-mib', '7000', '--inkling-metal-mib', '8200',
                                            '--inkling-kv-format', 'int8','--inkling-thinking-budget','0',
                                            '--inkling-trial-sha256','b'*64])
        self.assertEqual(port, 8080)
        with patch('switch.Worker') as launch:
            launch.return_value = Mock(model=QWEN)
            launch.return_value.proc.poll.return_value = None
            self.use(QWEN)
            self.assertEqual(self.router.stats()['context'], 204800)
            launch.return_value = Mock(model=INKLING)
            launch.return_value.proc.poll.return_value = None
            self.use(INKLING)
            self.assertEqual(self.router.stats()['context'], 65536)
        self.assertEqual(launch.call_args_list, [call(QWEN, 204800, 'balanced', metal_mib=7000),
                                                call(INKLING, 65536, 'balanced', metal_mib=8200, kv_format='int8',
                                                     thinking_budget=0, inkling_trial_sha256='b'*64)])

    def test_unsupported_size_rejected_before_launch(self):
        for flag, value in [('--ctx', '204801'), ('--inkling-ctx','0'), ('--qwen4-ctx','204801'),
                            ('--inkling-metal-mib','11001'), ('--qwen4-metal-mib','-1'),
                            ('--inkling-kv-format','nvfp4'),('--inkling-trial-sha256','invalid')]:
            with self.subTest(flag=flag), patch('sys.stderr'), self.assertRaises(SystemExit):
                switch.configure([flag, value])

    def test_blocked_cleanup_refuses_second_model(self):
        with patch.object(switch, 'Worker', self.worker):
            first = self.use(QWEN)
            first.close.side_effect = RuntimeError('still running')
            with self.assertRaises(RuntimeError):
                self.use(INKLING)
        self.assertIs(first, self.router.worker)
        self.assertEqual(self.events, [('start', QWEN)])

    def test_cancelled_waiter_does_not_displace_active_model(self):
        with patch.object(switch, 'Worker', self.worker):
            with self.router.reserve(QWEN, lambda: False), self.assertRaises(switch.Cancelled):
                with self.router.reserve(INKLING, lambda: True):
                    self.fail('cancelled request acquired the worker')
        self.assertEqual(self.events, [('start', QWEN)])

    def test_cancelled_load_cleans_up_and_releases_lock(self):
        with patch.object(switch, 'Worker') as launch:
            launch.return_value.ready.side_effect = switch.Cancelled
            with self.assertRaises(switch.Cancelled):
                self.use(INKLING)
            launch.return_value.close.assert_called_once()
        self.assertIsNone(self.router.worker)
        self.assertFalse(self.router.lock.locked())

    def test_dead_worker_is_drained_before_restarting(self):
        with patch.object(switch, 'Worker', self.worker):
            self.use(QWEN).proc.poll.return_value = 1
            self.use(QWEN)
        self.assertEqual(self.events, [('start', QWEN), ('exit', QWEN), ('start', QWEN)])

    def test_idle_pressure_exit_drains_sessions(self):
        with patch.object(switch, 'Worker', self.worker):
            with self.router.reserve(QWEN, lambda: False) as worker:
                worker.proc.poll.return_value = 1
                self.router.reap()
                self.assertIs(self.router.worker, worker)
            self.router.reap()
        self.assertIsNone(self.router.worker)
        self.assertEqual(self.events, [('start', QWEN), ('exit', QWEN)])


class Worker(unittest.TestCase):
    def setUp(self):
        with patch('switch.ephemeral_port', return_value=47891), patch('switch.subprocess.Popen') as popen:
            self.proc = popen.return_value
            self.proc.pid = 31
            self.proc.poll.return_value = None
            self.worker = switch.Worker(INKLING, 16384, 'balanced')
            popen.assert_called_once_with([sys.executable, str(switch.LAUNCHER), '--model', 'inkling',
                                           '--ctx', '16384', '--memory-profile', 'balanced',
                                           '--port', '47891'], start_new_session=True)
        self.state = dict(ready=True, instance=dict(id='abc', pid=32, model=switch.TARGETS['inkling'].repo),
                          maximum_context_tokens=16384, streamed_experts=dict(experts=3072, staging_bytes=438304768))

    def test_identity_and_alias_required(self):
        with patch.object(self.worker, 'members', return_value={31, 32}), patch('switch.read_local') as read:
            read.return_value = dict(ready=True, instance=dict(id='abc', pid=555))
            with self.assertRaisesRegex(RuntimeError, 'private port'):
                self.worker.check()
            read.side_effect = [self.state, {'data':[{'id': QWEN}]}]
            with self.assertRaisesRegex(RuntimeError, 'wrong model'):
                self.worker.check()
            read.side_effect = [self.state, {'data':[{'id': INKLING}]}]
            self.assertTrue(self.worker.check())
            self.state['instance']['id'] = 'replaced'
            read.side_effect = [self.state]
            with self.assertRaisesRegex(RuntimeError, 'instance changed'):
                self.worker.check()

    def test_override_arguments_passed_to_guard(self):
        with patch('switch.ephemeral_port', return_value=40501), patch('switch.subprocess.Popen') as launch:
            switch.Worker(INKLING, 32768, 'balanced', kv_format='int8', metal_mib=8192)
            launch.assert_called_once_with([sys.executable, str(switch.LAUNCHER), '--model', 'inkling',
                                           '--ctx', '32768', '--memory-profile', 'balanced', '--port', '40501',
                                           '--metal-mib','8192', '--kv-format','int8'], start_new_session=True)

    def test_only_observed_private_sessions_stopped(self):
        with patch('switch.family', return_value={31, 32, 33}), \
             patch('switch.os.getsid', side_effect={31:31, 32:32, 33:32}.__getitem__), \
             patch('switch.os.killpg', side_effect=ProcessLookupError) as kill:
            self.proc.wait.side_effect = lambda timeout: setattr(self.proc.poll, 'return_value', 0)
            self.worker.close()
        self.proc.terminate.assert_called_once()
        self.proc.wait.assert_called_once()
        kill.assert_has_calls([call(31, signal.SIGTERM), call(32, signal.SIGTERM)], any_order=True)
        self.assertEqual({args[0] for args, _ in kill.call_args_list}, {31, 32})


class API(unittest.TestCase):
    def setUp(self):
        h = self.h = switch.Handler.__new__(switch.Handler)
        h.path = switch.CHAT
        h.server = SimpleNamespace(server_port=8080, switch=switch.Switch(16384, 'balanced'))
        h.headers = Message()
        h.headers['Host'] = '127.0.0.1:8080'
        h.reply = Mock()
        h.send_response, h.send_header, h.end_headers = Mock(), Mock(), Mock()
        h.disconnected = Mock(return_value=False)
        h.wfile = BytesIO()

    def test_models_match_opencode_without_launch(self):
        h = self.h
        _, h.server.switch = switch.configure([])
        h.path = '/v1/models'
        h.do_GET()
        code, models = h.reply.call_args.args
        self.assertEqual(code, 200)
        config = json.loads((ROOT/'examples/opencode.dual.v1.json').read_text())
        aliases = config['provider']['q4m1']['models']
        self.assertEqual(set(aliases), {QWEN, INKLING})
        self.assertEqual({item['id']:item['max_model_len'] for item in models['data']},
                         {key: value['limit']['context'] for key, value in aliases.items()})
        self.assertIsNone(h.server.switch.worker)

    def test_shared_and_specific_limit_advertisement(self):
        h = self.h
        _, h.server.switch = switch.configure(['--ctx', '8192', '--qwen4-ctx', '131072'])
        h.path = '/v1/models'
        h.do_GET()
        models = h.reply.call_args.args[1]
        for field in ('max_model_len', 'context_length'):
            self.assertEqual({x['id']:x[field] for x in models['data']}, {QWEN:131072, INKLING:8192})
        h.path = switch.CHAT
        body = json.dumps(dict(model=INKLING, max_tokens=8193)).encode()
        h.headers['Content-Length'] = str(len(body))
        h.rfile = BytesIO(body)
        h.do_POST()
        self.assertEqual(h.reply.call_args.args[0], 400)
        self.assertIsNone(h.server.switch.worker)

    def test_disallow_release_and_external_origin(self):
        h = self.h
        h.path = '/v1/memory/release'
        h.do_POST()
        self.assertEqual(h.reply.call_args.args[0], 404)
        h.path = switch.CHAT
        h.headers['Origin'] = 'https://remote.example'
        h.do_POST()
        self.assertEqual(h.reply.call_args.args[0], 403)
        del h.headers['Origin']
        h.headers.replace_header('Host', 'remote.example')
        h.do_POST()
        self.assertEqual(h.reply.call_args.args[0], 403)

    def test_invalid_model_and_request_size(self):
        h = self.h
        h.headers['Content-Length'] = '0'
        for body, code in ((b'[]', 400), (b'{"model":"remote"}', 404), (b'{"model":{}}', 404)):
            h.headers.replace_header('Content-Length', str(len(body)))
            h.rfile = BytesIO(body)
            h.do_POST()
            self.assertEqual(h.reply.call_args.args[0], code)
        h.headers.replace_header('Content-Length', str(9*1024*1024))
        h.do_POST()
        self.assertEqual(h.reply.call_args.args[0], 413)
        self.assertIsNone(h.server.switch.worker)

    def test_full_queue_rejects_before_reading_body(self):
        h = self.h
        h.server.switch.pending = threading.BoundedSemaphore(1)
        with h.server.switch.pending:
            h.do_POST()
        self.assertEqual(h.reply.call_args.args[0], 429)
        self.assertIsNone(h.server.switch.worker)

    @patch('switch.http.HTTPConnection')
    def test_relay_preserves_tools_and_sse(self, connect):
        h = self.h
        worker = MagicMock(port=45789,ctx=16384)
        req = b'{"model":"inkling-2-mini","stream":true,"tools":[{"type":"function"}]}'
        chunks = [b'data: {"choices":[{"delta":{"tool_calls":[]}}]}\n\n', b'data: [DONE]\n\n']
        response = connect.return_value.getresponse.return_value.__enter__.return_value
        response.read1.side_effect = chunks+[b'']
        response.getheader.return_value = 'text/event-stream'
        response.status = 200
        h.relay(worker, req)
        connect.assert_called_once_with('127.0.0.1', 45789, timeout=600)
        worker.check.assert_called_once()
        connect.return_value.request.assert_called_once_with('POST', switch.CHAT, req,
                                                              {'Content-Type':'application/json'})
        self.assertEqual(h.wfile.getvalue(), b''.join(chunks))
        self.assertEqual(h.server.switch.completed, 1)

    @patch('switch.http.HTTPConnection')
    def test_disconnect_aborts_upstream(self, connect):
        h = self.h
        h.disconnected.return_value = True
        shutdown = threading.Event()
        connect.return_value.sock.shutdown.side_effect = lambda how: shutdown.set()
        response = connect.return_value.getresponse.return_value.__enter__.return_value
        response.read1.side_effect = lambda size: b'' if shutdown.wait(2) else self.fail('no disconnect')
        with self.assertRaises(switch.Cancelled):
            h.relay(MagicMock(port=45789,ctx=204800), b'{}')
        connect.assert_called_once_with('127.0.0.1',45789,timeout=14400)
        connect.return_value.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
