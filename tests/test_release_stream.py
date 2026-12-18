"""Exact-prefix OpenCode qualification. No weights or external network required."""
from contextlib import contextmanager, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from dual_bench import fit_counted
import release_stream as stream


def status(count=0, fresh=0, cached=0):
    return dict(instance=dict(id='fixture'), requests=dict(submitted=count, completed=count),
                metrics=dict(prefill_input_tokens=fresh), cache=dict(reused_tokens=cached))


def output(n, cached):
    return dict(timings=dict(cache_n=cached, prompt_n=n, prompt_ms=10,
                             predicted_n=12, predicted_ms=1000, predicted_per_second=11),
                metrics=dict(request_latency=dict(ttft_ms=10), prefill=dict(tokens=n-cached),
                             cache=dict(matched_tokens=cached, deduplicated_tokens=0),
                             decode=dict(tokens=11)),
                usage=dict(prompt_tokens=n, completion_tokens=12, total_tokens=n+12,
                           prompt_tokens_details=dict(cached_tokens=cached),
                           completion_tokens_details=dict(reasoning_tokens=0)))


class Accounting(unittest.TestCase):
    def row(self, text='641783, 21, 104\nreturn price * qty', finish='stop'):
        turn = dict(first_stdout_s=.22, wall_s=1.3, text=text, matches=True,
                    steps=[dict(reason=finish,tokens=dict(reasoning=0))], completed=True,
                    input_tokens=116, cache_read_tokens=1008, tools=[], output_tokens=12,
                    prompt_sha256='sha')
        return dict(planned=1124, append=100, qty=8, sha256='sha', turn=turn,
                    before=status(1,1024), after=status(2,1140,1008),
                    stream_text=text, finish_reason=finish, session_s=.01, request_s=.04,
                    forward_s=.09, headers_s=.10, stream_visible_s=.20, sse_done_s=1.2,
                    **output(1124,1008))

    def test_cached_suffix_rounding_and_visibility(self):
        row = self.row()
        stream.check(row,'fixture',192)
        self.assertEqual((row['fresh'],row['cached']), (116,1008))
        self.assertEqual(row['replay'],16)
        self.assertEqual((row['prefill_tps'],row['generation_tps']), (11600,11))
        self.assertAlmostEqual(row['delivery_s'],.02)
        self.assertTrue(row['visible_before_done'] and row['passed'])

    def test_quality_is_distinct_from_transport(self):
        for row in (self.row(finish='length'), self.row('641783, 21, 104\nreturn price * qty\nExtra.'),
                    self.row('641783, 20, 91\nreturn price * qty')):
            stream.check(row,'fixture',192)
            self.assertFalse(row['passed'])

    def test_length_capture_opt_in_keeps_terminal_client_strict(self):
        usage = dict(input=500,output=20,cache=dict(read=0,write=0))
        history = [dict(info=dict(id='user')),
                   dict(info=dict(id='assistant',role='assistant',providerID='q4m1',
                                  modelID='model',time=dict(completed=1),finish='length',
                                  tokens=usage), parts=[dict(type='text',text='partial')])]
        def row():
            return dict(user_message='user', steps=[],text='partial',first_stdout_s=.5)
        with self.assertRaisesRegex(RuntimeError,'truncated'):
            stream.client.reconcile(history,row(),'model')
        capture = row()
        stream.client.reconcile(history,capture,'model',allow_length=True)
        self.assertEqual(capture['steps'][0]['reason'],'length')

    def test_reject_drifted_or_incomplete_capture(self):
        for path, value in [('after.instance.id','different'), ('after.requests.completed',3),
                            ('planned',1123),('metrics.prefill.tokens',110),
                            ('usage.prompt_tokens_details.cached_tokens',0),
                            ('after.cache.reused_tokens',0), ('metrics.cache.deduplicated_tokens',1),
                            ('stream_text','wrong'), ('turn.prompt_sha256','missing'),
                            ('turn.cache_read_tokens',0), ('turn.output_tokens',0), ('sse_done_s',.08),
                            ('timings.predicted_ms',0), ('timings.prompt_ms',float('nan'))]:
            with self.subTest(path=path), self.assertRaises(RuntimeError):
                row = dest = self.row()
                parts = path.split('.')
                for key in parts[:-1]:
                    dest = dest[key]
                dest[parts[-1]] = value
                stream.check(row,'fixture',192)

    def test_reject_off_host_and_missing_reply_space(self):
        with self.assertRaises(RuntimeError), stream.observer('https://example.com'):
            self.fail()
        with self.assertRaises(RuntimeError):
            stream.incremental(None, 66560, 65536, 192, {}, None, None)

    def test_incorrect_output_or_premature_edits_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp).resolve()
            for name, source in stream.client.FILES.items():
                (cwd/name).write_text(source)
            tools = [dict(tool='read',path=n,status='completed',duration_ms=8) for n in stream.client.FILES]
            first = dict(text='20,91\nWrong operation',tools=tools)
            result = dict(turns=[first])
            stream.inspect_turn(cwd,result)
            self.assertTrue(first['passed'])
            (cwd/'billing.py').write_text('')
            stream.inspect_turn(cwd,result)
            self.assertFalse(first['passed'])
            result.update(fixture=dict(edited=''))
            last = dict(text='BILL-473,55',tools=[])
            result['turns'].extend([{},last])
            stream.inspect_turn(cwd,result)
            self.assertFalse(last['passed'])


class Provider(BaseHTTPRequestHandler):
    """Stand-in counts whitespace-delimited words, never actual model tokens."""
    def log_message(self,*args):
        pass

    def reply(self,payload):
        self.send_response(200)
        self.send_header('Content-type','application/json')
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def do_GET(self):
        if self.path != '/status':
            self.send_error(404)
            return
        self.reply(status(len(self.server.bodies), self.server.fresh, self.server.cached))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        n = (1024 if body.get('tools') else sum(len(m['content'].split()) for m in body['messages']))
        if self.path == stream.CHAT+'/count_tokens':
            self.reply(dict(input_tokens=n))
            return
        if self.path != stream.CHAT:
            self.send_error(404)
            return
        s = self.server
        s.bodies.append(body)
        cached = max(0,s.previous-16)
        s.previous = n
        s.fresh += n-cached
        s.cached += cached
        self.send_response(200)
        self.send_header('Content-type','text/event-stream')
        self.end_headers()
        def send(delta, finish=None, **extra):
            data = dict(id='chatcmpl-test',model=body['model'],created=1,object='chat.completion.chunk',
                        choices=[] if 'usage' in extra else [dict(delta=delta,index=0,finish_reason=finish)],
                        **extra)
            self.wfile.write(('data: '+json.dumps(data)+'\n\n').encode())
            self.wfile.flush()
        result = output(n,cached)
        send(dict(role='assistant',content=''))
        if body.get('tools'):
            i = len(s.bodies)-1
            actions = {0: ('read',dict(filePath='billing.py')),
                       1: ('read',dict(filePath='test_billing.py')),
                       3: ('edit',dict(filePath='billing.py',oldString='price + quantity',
                                       newString='price * quantity'))}
            if i in actions:
                tool, args = actions[i]
                send(dict(tool_calls=[dict(index=0,id=f'call_{i}',type='function',
                                           function=dict(name=tool,arguments=json.dumps(args)))]))
                send({}, 'tool_calls')
            else:
                answers = {2:'20,91\nAdds instead of multiplying.',4:'Fixed the expression.',5:'BILL-473,57'}
                send(dict(content=answers[i]))
                send({}, 'stop')
            send({}, usage=result['usage'])
            self.wfile.write(b'data: [DONE]\n\n')
            return
        qty = stream.QUANTITIES[len(s.bodies)-1]
        if qty==9:
            # The first nonempty content is the visibility boundary. Keep
            # separate reasoning counters out of the visible text.
            result['usage']['completion_tokens_details']['reasoning_tokens'] = 2
            send(dict(reasoning_content='private rationale'))
        send(dict(content='641783, '))
        s.early.append(s.visible.wait(3))
        s.visible.clear()
        send(dict(content=f'{13+qty}, {13*qty}\nreturn price * qty'))
        send({}, 'stop', timings=result.pop('timings'))
        send({}, **result)
        self.wfile.write(b'data: [DONE]\n\n')


@contextmanager
def provider():
    with ThreadingHTTPServer(('127.0.0.1', 0), Provider) as server:
        server.bodies, server.early, server.visible = [], [], threading.Event()
        server.previous = server.fresh = server.cached = 0
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


@unittest.skipUnless(os.getenv('Q4_TEST_OPENCODE_MOCK') == '1','opt-in localhost OpenCode integration')
class InstalledClient(unittest.TestCase):
    @patch.object(stream, 'swap_used_mib', return_value=0)
    def test_real_events_and_provider_boundary(self, _swap):
        for key, target in stream.TARGETS.items():
            with self.subTest(model=key), provider() as backend:
                class Sink(io.StringIO):
                    def flush(self):
                        if self.getvalue().rstrip().endswith('641783,'):
                            backend.visible.set()
                data = dict(model_id=target.alias, initial=status(), runs=[])
                length = 200000 if key=='qwen4' else 131072
                with redirect_stdout(Sink()):
                    stream.incremental(f'http://127.0.0.1:{backend.server_port}', length+4096, length, 192,
                                       data, lambda: None, fit_counted)
                self.assertEqual(backend.early,[True]*4)
                self.assertEqual([r['planned'] for r in data['runs']],[length+x for x in (0,100,350,850)])
                self.assertEqual([r['fresh'] for r in data['runs']],[length,116,266,516])
                session, = data['stream_sessions']
                self.assertGreater(session['startup_s'],0)
                self.assertGreater(session['calibration_s'],0)
                text = ''
                for row, body in zip(data['runs'],backend.bodies,strict=True):
                    text += row['suffix']
                    self.assertTrue(row['visible_before_done'] and row['passed'])
                    self.assertEqual(body['messages'][-1],dict(role='user',content=text))
                    self.assertEqual(body['cache_salt'],session['cache_salt'])
                    self.assertEqual(body.get('thinking_token_budget'),0 if key=='inkling' else None)
                    self.assertEqual(row['forwarded_hash'],stream.body_hash(body))
                    self.assertEqual((body['seed'],body['temperature'],body['max_tokens']),(42,0,192))

    def test_coding_workflow_and_timings(self):
        for key in stream.TARGETS:
            with self.subTest(model=key), provider() as backend, tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp)/'workflow.json'
                with redirect_stdout(io.StringIO()):
                    code = stream.coding_session(backend.server_port,key,dest,8192)
                result = json.loads(dest.read_text())
                self.assertEqual(code,0,result)
                self.assertTrue(result['completed'] and result['passed'])
                self.assertEqual(len(backend.bodies),6)
                self.assertEqual([m['content'] for m in backend.bodies[-1]['messages'] if m['role']=='user'],
                                 list(stream.CODING))
                self.assertTrue(result['fixture']['test']['passed'])
                self.assertLess(result['startup_s'],result['total_s'])
                for turn in result['turns']:
                    self.assertLess(turn['first_stdout_s'],turn['wall_s'])
                    for tool in turn['tools']:
                        self.assertGreaterEqual(tool['duration_ms'],0)
                        self.assertLess(tool['seconds'],turn['wall_s'])


if __name__ == '__main__':
    unittest.main()
