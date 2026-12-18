"""Unit tests and an opt-in real OpenCode test with an offline mock provider."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import opencode_stream as stream


def options(fixture=False, port=8080):
    return SimpleNamespace(ctx=16384, tokens=512, timeout=30, model='qwen4', fixture=fixture, port=port)


def event(kind, session='current', **props):
    return dict(type=kind, properties=dict(sessionID=session, **props))


class StreamingTests(unittest.TestCase):
    def test_only_current_assistant_text_and_no_final_duplicate(self):
        def part(id, kind, message='assistant'):
            return event('message.part.updated', part=dict(type=kind, id=id, messageID=message))
        def delta(id, text, session='current'):
            return event('message.part.delta', session, field='text', partID=id,
                         messageID='assistant', delta=text)
        data = [event('message.updated', info=dict(id='assistant', role='assistant')),
                part('secret','reasoning'), delta('secret','hidden'),
                part('visible','text'), delta('visible','other session','other'),
                delta('visible','hello '), delta('visible','🪴'), part('visible','text'), event('session.idle')]
        wire = io.BytesIO(b': hello\n\n'+b''.join(
            b'data: '+json.dumps(x).encode()+b'\r\n\r\n' for x in data))
        row, out = dict(deltas=[], text=''), io.StringIO()
        stream.consume(stream.events(wire), 'current', row, out, stream.time.perf_counter(), 5)
        self.assertEqual(out.getvalue(), 'hello 🪴')
        self.assertEqual([n for _, n in row['deltas']], [6, 1])
        self.assertLessEqual(row['first_stdout_s'], row['last_stdout_s'])
        self.assertLessEqual(row['last_stdout_s'], row['idle_s'])

    def test_partial_or_waiting_stream_fails(self):
        for events in ([], [event('permission.asked')], [event('session.error')]):
            with self.assertRaises(RuntimeError):
                stream.consume(iter(events), 'current', {}, io.StringIO(), stream.time.perf_counter(), 5)

    def test_permissions_and_static_check(self):
        for fixture in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                cwd, env = stream.setup(Path(tmp).resolve(), options(fixture))
                cfg = json.loads(Path(env['OPENCODE_CONFIG']).read_text())
                self.assertEqual(cfg['enabled_providers'], ['q4m1'])
                self.assertEqual(env['OPENCODE_DISABLE_MODELS_FETCH'], '1')
                self.assertFalse(cfg['lsp'] or cfg['formatter'])
                self.assertEqual(cfg['permission']['*'], 'deny')
                if not fixture:
                    self.assertEqual(cfg['permission'], {'*':'deny'})
                    continue
                self.assertEqual({Path(p).name for p, rule in cfg['permission']['edit'].items()
                                  if rule=='allow'}, {'billing.py'})
                calls = [dict(tool='read', path=n, status='completed') for n in stream.FILES]
                calls.append(dict(tool='edit', path='billing.py', status='completed'))
                self.assertFalse(stream.verify_fixture(cwd, calls)['passed'])
                corrected = stream.FILES['billing.py'].replace('+', '*')
                (cwd/'billing.py').write_text(corrected)
                self.assertTrue(stream.verify_fixture(cwd, calls)['passed'])
                self.assertFalse(stream.verify_fixture(cwd, calls[:-1])['passed'])
                (cwd/'test_billing.py').write_text('')
                self.assertFalse(stream.verify_fixture(cwd, calls)['passed'])
                for source in ('raise Exception()', corrected+'\npass', corrected.replace('*', '**'),
                               '@decorator\n'+corrected, 'x'*4097):
                    self.assertEqual(stream.cases(source), [])

    def test_isolated_interpreter_accepts_only_exact_multiplication_and_fixed_test(self):
        test = stream.FILES['test_billing.py'].encode()
        good = stream.FILES['billing.py'].replace('+', '*').encode()
        actual = stream.run_test(good, test)
        self.assertTrue(actual['passed'])
        self.assertEqual(actual['returncode'], 0)
        self.assertEqual(actual['stdout'], 'test_total passed\n')
        with patch.object(stream.subprocess, 'run') as spawn:
            for source in [good+b'pass\n', b'# coding: unicode_escape\n'+good,
                           b'import os\n'+good, good.replace(b'*', b'**'), good.replace(b'*', b'+'),
                           good.replace(b'price * quantity', b'price * quantity or quit()')]:
                self.assertFalse(stream.run_test(source, test)['executed'])
            self.assertFalse(stream.run_test(good, test+b'\n')['executed'])
            spawn.assert_not_called()
            spawn.side_effect = stream.subprocess.TimeoutExpired('test', 5)
            timeout = stream.run_test(good, test)
            self.assertTrue(timeout['timed_out'])
            self.assertFalse(timeout['passed'])
            args, kwargs = spawn.call_args
            self.assertTrue(Path(args[0][0]).is_absolute())
            self.assertEqual(args[0][1:4], ['-I', '-S', '-B'])
            self.assertEqual(kwargs['env'], {})
            self.assertFalse(Path(kwargs['cwd']).exists())


class MockProvider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.append(body)
        self.send_response(200)
        self.send_header('Content-type', 'text/event-stream')
        self.end_headers()
        n = sum(m['role'] == 'tool' for m in body['messages'])
        actions = [('read', dict(filePath='billing.py')), ('read', dict(filePath='test_billing.py')),
                   ('edit', dict(filePath='billing.py', oldString='price + quantity',
                                 newString='price * quantity'))]
        def send(delta, finish=None):
            data = dict(id='chatcmpl-test', model=body['model'], created=1, object='chat.completion.chunk',
                        choices=[dict(delta=delta, index=0, finish_reason=finish)])
            if finish:
                data['usage'] = dict(prompt_tokens=80, completion_tokens=12, total_tokens=92,
                                     prompt_tokens_details=dict(cached_tokens=16 if len(self.server.requests)>1 else 0))
            self.wfile.write(('data: '+json.dumps(data)+'\n\n').encode())
            self.wfile.flush()
        send(dict(role='assistant'))
        if self.server.fixture and n<len(actions):
            tool, args = actions[n]
            send(dict(tool_calls=[dict(index=0, id='call_'+str(n), type='function',
                                       function=dict(name=tool, arguments=json.dumps(args)))]))
            send({}, 'tool_calls')
        else:
            send(dict(content='Visible '))
            # Hold the last chunk until stdout was actually flushed by the client.
            self.server.incremental.append(self.server.visible.wait(3))
            self.server.visible.clear()
            send(dict(content='answer.'))
            send({}, 'stop')
        self.wfile.write(b'data: [DONE]\n\n')


@contextmanager
def mock_provider(fixture):
    with ThreadingHTTPServer(('127.0.0.1', 0), MockProvider) as provider:
        provider.requests, provider.incremental = [], []
        provider.fixture, provider.visible = fixture, threading.Event()
        thread = threading.Thread(target=provider.serve_forever, daemon=True)
        thread.start()
        try:
            yield provider
        finally:
            provider.shutdown()
            thread.join()


@unittest.skipUnless(os.getenv('Q4_TEST_OPENCODE_MOCK') == '1', 'opt-in localhost OpenCode integration')
class OpenCodeIntegration(unittest.TestCase):
    def test_stream_and_fixture(self):
        for fixture in (False, True):
            with self.subTest(fixture=fixture), mock_provider(fixture) as provider:
                class Sink(io.StringIO):
                    def flush(self):
                        if self.getvalue().endswith('Visible '):
                            provider.visible.set()
                prompts = [stream.FIXTURE] if fixture else ['First question.', 'What did I ask?']
                result = dict(alias='qwen4-35b-a3b', turns=[])
                output = Sink()
                stream.run(options(fixture, provider.server_port), prompts, result, output)
                self.assertEqual(output.getvalue(), 'Visible answer.\n'*len(prompts))
                self.assertEqual(provider.incremental, [True]*len(prompts))
                self.assertTrue(result['passed'])
                self.assertEqual(len(provider.requests), 4 if fixture else 2)
                for req in provider.requests:
                    self.assertEqual({t['function']['name'] for t in req.get('tools', [])},
                                     {'read','edit'} if fixture else set())
                    self.assertEqual(req['max_tokens'], 512)
                    self.assertTrue(req['stream_options']['include_usage'])
                if fixture:
                    self.assertTrue(result['fixture']['passed'])
                    self.assertEqual(result['fixture']['test']['returncode'], 0)
                    turn = result['turns'][0]
                    self.assertTrue(turn['matches'])
                    self.assertEqual([t['tool'] for t in turn['tools']], ['read', 'read', 'edit'])
                    self.assertLess(turn['tools'][-1]['seconds'], turn['first_stdout_s'])
                else:
                    self.assertIn('First question.', [m['content'] for m in provider.requests[1]['messages']])
                    self.assertEqual(result['turns'][1]['cache_read_tokens'], 16)
                    self.assertEqual(result['turns'][1]['input_tokens'], 64)


if __name__ == '__main__':
    unittest.main()
