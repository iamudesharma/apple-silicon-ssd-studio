"""Local fixtures only. Never contact the model server."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import fidelity as f


MODEL = 'inkling-2-mini'
ANSWERS = {
    'pagination_bug': 'def pages(total, size): return (total+size-1)//size',
    'ledger': 'def reserve(deltas):\n    a,b=0,0\n    for n in deltas:\n        a+=n\n        b=min(a,b)\n    return -b',
    'lru_trace': '{"hits":3,"misses":7,"evicted":["B","C","A","B"],"oldest_first":["D","E","A"]}',
    'tariff_revision': 'def cost(n): return min(max(n-3,0),20)*4+max(n-23,0)*2',
}
REVISED = ('def cost(n):\n    v=min(max(n-3,0),20)*4+max(n-23,0)*2\n'
           '    return min(120, v*3//4 if n>=50 else v)')


def fixture(text, model=MODEL, cached=0, finish='stop'):
    return dict(model=model, choices=[dict(index=0, finish_reason=finish,
                                            message=dict(role='assistant', content=text))],
                usage=dict(prompt_tokens=90, completion_tokens=8,
                           completion_tokens_details=dict(reasoning_tokens=0)),
                timings=dict(cache_n=cached, prompt_ms=750, predicted_n=8, predicted_ms=500),
                metrics=dict(decode=dict(tokens=7), request_latency=dict(ttft_ms=820),
                             cache=dict(deduplicated_tokens=0)))


def sse(model=MODEL):
    def part(delta, finish_reason=None):
        return dict(model=model, id='chat-1',
                    choices=[dict(index=0, delta=delta, finish_reason=finish_reason)])
    data = fixture('', model)
    frames = [part(dict(role='assistant', content='')),
              part(dict(tool_calls=[dict(index=0, id='call_1', type='function',
                                         function=dict(name='lookup', arguments=''))])),
              part(dict(tool_calls=[dict(index=0, function=dict(arguments='{"filename":"src/'))])),
              part(dict(tool_calls=[dict(index=0, function=dict(arguments='cache.cpp","line":37}'))])),
              dict(part({}, 'tool_calls'), timings=data['timings']),
              dict(model=model, id='chat-1', choices=[], usage=data['usage'], metrics=data['metrics'])]
    return ': keepalive\n\n' + ''.join('data: ' + json.dumps(x) + '\n\n' for x in frames) + 'data: [DONE]\n\n'


def mock_send(address, row, timeout):
    name, payload = row['name'], row['payload']
    model = payload['model']
    row.update(http_status=200, wall_s=0.2)
    if name == 'streamed_tool':
        row['raw'] = sse(model)
        return f.join_stream(row['raw'], model)
    if name == 'schema':
        text = '{"stock":9,"sku":"MX3"}'
    elif name.count('.') == 2:
        _, case, turn = name.split('.')
        text = ANSWERS[case] if turn == '1' else REVISED
    else:
        text = row['expected']
    return fixture(text, model, cached=32 if name in ('branch_a', 'branch_b') else 0)


class FidelityChecks(unittest.TestCase):
    def test_strict_schema_and_value(self):
        fields = f.ANSWERS['schema']
        self.assertEqual(f.object_check('{"stock":9,"sku":"MX3"}', fields), (True, True))
        self.assertEqual(f.object_check('{"stock":8,"sku":"MX3"}', fields), (True, False))
        for wrong in ('{"stock":true,"sku":"MX3"}', '{"stock":9.0,"sku":"MX3"}',
                      '{"stock":9,"sku":"MX3","stock":9}', '{"stock":9,"sku":"MX3","k":1}',
                      '{"stock":NaN,"sku":"MX3"}', 'text {"stock":9,"sku":"MX3"}'):
            self.assertEqual(f.object_check(wrong, fields), (False, False))

    def test_no_explanation_means_exact(self):
        for answer in ('AMBER\n', ' AMBER', 'Answer: AMBER', 'AMBER because it is required'):
            self.assertFalse(f.grade(fixture(answer), MODEL, 'AMBER')['passed'])
        self.assertEqual(f.grade(fixture('39', finish='length'), MODEL, '39')['status'], 'truncated')
        with self.assertRaises(ValueError):
            f.grade(fixture('39'), 'wrong', '39')

    def test_original_checker_and_strict_shape_separate(self):
        task = f.coding.CASES['pagination_bug'][0]
        fenced = '\x60\x60\x60python\n' + ANSWERS['pagination_bug'] + '\n\x60\x60\x60'
        grade = f.grade(fixture(fenced), MODEL, task=task)
        self.assertTrue(grade['passed'])
        self.assertFalse(grade['format_passed'])
        bad = f.grade(fixture('def pages(n,s): return max(1,(n+s-1)//s)'), MODEL, task=task)
        self.assertFalse(bad['passed'])
        self.assertTrue(bad['format_passed'])
        lru = f.grade(fixture(ANSWERS['lru_trace'].replace('3', '4')), MODEL,
                      task=f.coding.CASES['lru_trace'][0])
        self.assertTrue(lru['format_passed'])
        self.assertFalse(lru['passed'])

    def test_streamed_tool_never_executed(self):
        def score(raw):
            return f.grade(f.join_stream(raw, MODEL), MODEL, f.ANSWERS['streamed_tool'],
                           name='streamed_tool')['passed']
        self.assertTrue(score(sse()))
        for change in (('lookup','run'), ('cache.cpp', 'cache.h'), ('37}', '38}'),
                       ('"call_1"', '""'), ('"tool_calls"}', '"stop"}')):
            raw = sse().replace(*change)
            self.assertNotEqual(raw, sse())
            self.assertFalse(score(raw))
        for raw in (sse().split('data: [DONE]')[0], sse() + 'data: [DONE]\n',
                    sse().replace('chat-1', 'chat-2', 1), sse('other'),
                    sse().replace('"index": 0, "id":', '"index": 1, "id":')):
            with self.assertRaises(ValueError):
                score(raw)

    def test_no_server_and_no_redirects(self):
        for base in ('http://remote.test:8080', 'http://127.0.0.1:8080/v1/models',
                     'https://localhost:8080', 'http://user@127.0.0.1'):
            with self.assertRaises(ValueError):
                f.endpoint(base)
        with patch('fidelity.http.client.HTTPConnection') as connect:
            reply = connect.return_value.getresponse.return_value.__enter__.return_value
            reply.status = 302
            reply.read1.side_effect = [b'other endpoint', b'']
            row = dict(payload=dict(model=MODEL))
            with self.assertRaisesRegex(ValueError, 'HTTP 302'):
                f.send(f.endpoint('http://localhost:8123/v1'), row, 17)
            connect.assert_called_once_with('127.0.0.1', 8123, timeout=17)
            self.assertEqual(connect.return_value.request.call_args.args[:2], ('POST', f.CHAT))
            self.assertEqual(row['raw'], 'other endpoint')

    @patch('fidelity.send', side_effect=mock_send)
    def test_full_matched_run(self, send):
        for model in f.TARGETS.values():
            saved = []
            result = f.run('http://127.0.0.1:8080', model.alias,
                           lambda data: saved.append(len(data['rows'])))
            self.assertTrue(result['completed'])
            self.assertEqual(saved, [*range(1,22),21])
            self.assertEqual(result['protocol'], dict(passed=11, total=11))
            for variant in ('original', 'clarified'):
                self.assertEqual(result['coding'][variant]['correct'], 4)
            self.assertTrue(result['stop_pair_passed'])
            for name in ('branch_parity', 'fresh_ledger_parity'):
                self.assertTrue(result[name]['comparable'])
                self.assertTrue(result[name]['same_visible_text'])
                self.assertTrue(result[name]['both_correct'])
            rows = {r['name']:r for r in result['rows']}
            requests = {n:r['payload'] for n,r in rows.items()}
            for payload in requests.values():
                self.assertEqual((payload['temperature'], payload['seed']), (0,42))
            self.assertEqual(requests['branch_a']['messages'][:-1], requests['branch_b']['messages'][:-1])
            self.assertEqual(requests['branch_a']['cache_salt'], requests['branch_b']['cache_salt'])
            self.assertNotEqual(requests['branch_b']['cache_salt'], requests['branch_b_fresh']['cache_salt'])
            self.assertEqual(requests['original.tariff_revision.2']['messages'][1]['content'],
                             ANSWERS['tariff_revision'])
            self.assertEqual(requests['original.pagination_bug.1']['messages'][0]['content'],
                             f.coding.CASES['pagination_bug'][0].prompt)
            self.assertIn('zero pages', requests['clarified.pagination_bug.1']['messages'][0]['content'])
            self.assertEqual(rows['streamed_tool']['ttft_ms'], 820)
            self.assertEqual(rows['streamed_tool']['generation_tps'], 14)
            self.assertEqual(requests['bounded_reasoning']['thinking_token_budget'],32)
            self.assertEqual(requests['answer_only']['thinking_token_budget'],0)
        self.assertEqual(send.call_count,42)

    def test_same_wrong_answer_is_not_correctness_or_cache_evidence(self):
        def row(salt):
            response = fixture('12')
            return dict(payload=dict(cache_salt=salt), response=response, cached_tokens=0, cache_clean=True,
                        **f.grade(response, MODEL, '39'))
        a,b = row('a'),row('b')
        parity = f.parity(a,b,True)
        self.assertTrue(parity['same_visible_text'])
        self.assertFalse(parity['both_correct'])
        self.assertFalse(f.parity(a,b,False)['comparable'])
        self.assertFalse(f.parity(a,a,True)['comparable'])
        b['cache_clean'] = False
        self.assertFalse(f.parity(a,b,True)['comparable'])
        del b['response']['metrics']['cache']
        f.measure(b)
        self.assertIsNone(b['cache_clean'])
        self.assertFalse(f.parity(a,b,True)['comparable'])

    @patch('fidelity.send', side_effect=TimeoutError('deadline'))
    def test_transport_stops_without_retry(self, send):
        result = f.run('http://localhost', MODEL, lambda result: None)
        self.assertFalse(result['completed'])
        self.assertEqual(result['requests'],1)
        self.assertEqual(result['errors'],1)
        send.assert_called_once()

    @patch('fidelity.send', side_effect=mock_send)
    def test_cli_checkpoints_and_refuses_overwrite(self, send):
        with tempfile.TemporaryDirectory() as folder, patch('sys.stdout', new=io.StringIO()):
            out = Path(folder) / 'capture.json'
            args = ['--model','inkling','--suite','protocol','--out',str(out)]
            self.assertEqual(f.main(args),0)
            report = json.loads(out.read_text())
            self.assertTrue(report['completed'])
            self.assertEqual(report['models'][MODEL]['requests'],11)
            with self.assertRaises(FileExistsError):
                f.main(args)
            self.assertEqual(send.call_count,11)


if __name__ == '__main__':
    unittest.main()
