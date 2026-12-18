"""Exercise the coding probes with fixed responses, without a running server."""
import json
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from coding_cases import CASES, Task, grade, main, rescore, run


ANSWERS = [
    'def pages(total, size): return (total + size - 1) // size',
    '''def reserve(deltas):
    total, low = 0, 0
    for change in deltas:
        total += change
        low = min(low, total)
    return -low''',
    '{"oldest_first":["D","E","A"], "hits":3,"evicted":["B","C","A","B"],"misses":7}',
    '''def cost(n):
    if n <= 3:
        return 0
    if n <= 23:
        return 4*(n-3)
    return 80 + 2*(n-23)''',
    '''def cost(n):
    excess = max(0, n-3)
    price = min(excess, 20)*4 + max(0, excess-20)*2
    if n >= 50:
        price = (3*price)//4
    return min(price,120)''',
]


def fixture(text, cached=0):
    return dict(choices=[dict(finish_reason='stop', message=dict(role='assistant', content=text))],
                usage=dict(prompt_tokens=40, completion_tokens=21),
                timings=dict(prompt_n=40, cache_n=cached, prompt_ms=500,
                             predicted_n=21, predicted_ms=2000, draft_n=28, draft_n_accepted=12),
                metrics=dict(prefill=dict(tokens=40-cached), decode=dict(tokens=20),
                             request_latency=dict(ttft_ms=551), cache=dict(deduplicated_tokens=0)))


class CodingChecks(unittest.TestCase):
    def test_logical_not_has_sequence_truth_semantics(self):
        task = Task('', 32, 'empty', ((([],), 1), (([0],), 0), (([-3, 2],), 0)))
        for operand in ('xs', 'len(xs)', 'range(len(xs))'):
            with self.subTest(operand=operand):
                source = f'def empty(xs):\n    if not {operand}: return 1\n    return 0'
                self.assertTrue(grade(task, source)['passed'])
        for operand in ('-xs', '+xs', 'xs + xs', 'open("never")', '2**100'):
            with self.subTest(operand=operand):
                source = f'def empty(xs): return int(not ({operand}))'
                self.assertEqual(grade(task, source)['status'], 'unsupported')

    def test_inert_literal_guard(self):
        task = CASES['pagination_bug'][0]
        source = '''def pages(total, size):
    if total < 0 or size <= 0:
        raise ValueError("invalid input")
    return (total + size - 1)//size'''
        self.assertTrue(grade(task, source)['passed'])
        reached = grade(task, source.replace('total < 0', 'total <= 0'))
        self.assertEqual(reached['status'], 'incorrect')
        self.assertIn('guard reached', reached['reason'])
        for other in ('ValueError("invalid")', 'raise', 'raise ValueError',
                      'raise ValueError()', 'raise ValueError(0)',
                      'raise ValueError("bad") from None', 'raise TypeError("bad")',
                      'raise ValueError("bad", "extra")', 'raise ValueError(text="bad")',
                      'raise ValueError(open("never"))', 'raise ValueError(f"bad {size}")',
                      'raise ValueError("x"+"y")', 'raise builtins.ValueError("bad")'):
            with self.subTest(other=other):
                candidate = source.replace('raise ValueError("invalid input")', other)
                self.assertEqual(grade(task, candidate)['status'], 'unsupported')
        self.assertEqual(grade(task, 'def pages(x,y): return ValueError("no")')['status'], 'unsupported')

    @patch('coding_cases.bench.call')
    def test_rescore_cli_does_not_overwrite_captures(self, call):
        task = CASES['pagination_bug'][0]
        turn = dict(payload=dict(messages=[dict(role='user', content=task.prompt)]),
                    response=fixture(ANSWERS[0]), status='unsupported', passed=False)
        coding = dict(correct=0, model_id='model', cases=[dict(name='pagination_bug', turns=[turn])])
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/'capture.json', Path(tmp)/'score.json'
            raw = json.dumps(dict(coding=coding)).encode()
            src.write_bytes(raw)
            args = ['--rescore', str(src), '--out']
            main(args+[str(dst)])
            result = json.loads(dst.read_text())['captures'][0]
            self.assertEqual((result['original_correct'], result['correct']), (0, 1))
            self.assertEqual(result['source_sha256'], hashlib.sha256(raw).hexdigest())
            for output in (src, dst):
                with self.assertRaises(FileExistsError):
                    main(args+[str(output)])
            self.assertEqual(src.read_bytes(), raw)
        call.assert_not_called()
        turn['response']['choices'][0]['finish_reason'] = 'length'
        self.assertEqual(rescore(coding)['cases'][0]['status'], 'truncated')
        turn['payload']['messages'][0]['content'] = 'other prompt'
        with self.assertRaisesRegex(ValueError, 'prompt changed'):
            rescore(coding)

    def test_alternate_solutions(self):
        cases = [
            ('pagination_bug', 'def pages(x, size): return -(-x // size)'),
            ('pagination_bug', 'def pages(n,s): return n//s + (1 if n%s else 0)'),
            ('ledger', '''```python
def reserve(deltas):
    need = current = 0
    for i in range(len(deltas)):
        current += deltas[i]
        if current < 0:
            need -= current
            current = 0
    return need
```'''),
        ]
        for case, code in cases:
            with self.subTest(case=case, source=code):
                result = grade(CASES[case][0], code)
                self.assertTrue(result['passed'], result)

    def test_incorrect_results(self):
        for name, idx, code in [
            ('pagination_bug', 0, 'def pages(total, size): return total // size + 1'),
            ('pagination_bug', 0, 'def pages(total, size): return total // 0'),
            ('pagination_bug', 0, 'def pages(total, size):'),
            ('ledger', 0, 'def reserve(deltas): return max(0, -sum(deltas))'),
            ('lru_trace', 0, ANSWERS[2].replace('3,', '4,')),
            ('tariff_revision', 1, ANSWERS[3]),
            ('tariff_revision', 1, ANSWERS[4].replace('>= 50', '> 50')),
        ]:
            with self.subTest(case=name, source=code):
                self.assertEqual(grade(CASES[name][idx], code)['status'], 'incorrect')

    def test_iteration_over_tariff_units(self):
        code = ('def cost(n):\n    total=0\n    for i in range(n):\n'
                '        total+=0 if i<3 else (4 if i<23 else 2)\n    return total')
        task=CASES['tariff_revision'][0]
        self.assertTrue(grade(task,code)['passed'])
        self.assertEqual(grade(task,code.replace('range(n)','range(999999)'))['status'],'unsupported')
        inclusive=code.replace('range(n)','range(1,n+1)').replace('i<','i<=')
        self.assertTrue(grade(task,inclusive)['passed'])
        revised=inclusive.replace('return total','return min(int(total*3/4) if n>=50 else total,120)')
        self.assertTrue(grade(CASES['tariff_revision'][1],revised)['passed'])
        self.assertEqual(grade(task,'def cost(n): return int(n/4) + n/4')['status'],'unsupported')

    def test_unsupported_is_distinct_and_bounded(self):
        task = CASES['pagination_bug'][0]
        for body in ('while True: pass', 'return __import__("os")', 'return pages(n,s)',
                     'return n.__class__', 'return n ** s', 'return 2 * [0]', 'return [0] * 10',
                     'return 99999999999999999999999999999999999',
                     'return (n+s-1)//s if s else open("never")',
                     'for i in range(10000): return i',
                     'for i in range(64):\n        for j in range(64):\n            n+=1',
                     'return n'+' '*4096):
            with self.subTest(body=body[:40]):
                result = grade(task,'def pages(n,s):\n    '+body)
                self.assertEqual(result['status'], 'unsupported', result)

    @patch('coding_cases.bench.call')
    def test_matched_session_and_measurements(self, call):
        call.side_effect = [fixture(answer, 10 if i == 4 else 0) for i, answer in enumerate(ANSWERS)]
        snapshots = []
        result = run('http://127.0.0.1:8080', 'coding-model', snapshots.append)
        json.dumps(result, allow_nan=False)
        self.assertEqual([len(s['cases']) for s in snapshots], [1, 2, 3, 4])
        self.assertEqual([s['completed'] for s in snapshots], [False, False, False, True])
        self.assertEqual((result['correct'], result['total'], result['unsupported']), (4, 4, 0))
        self.assertEqual(result['summary']['prompt_tokens'], 200)
        self.assertEqual(result['summary']['prefill_tokens'], 190)
        self.assertEqual(result['summary']['mean_ttft_ms'], 551)
        self.assertEqual(result['summary']['generation_tps'], 10)
        self.assertEqual(result['summary']['prompt_tps'], 76)
        requests = [call.args[1] for call in call.call_args_list]
        self.assertEqual(len(set(p['cache_salt'] for p in requests)), 4)
        self.assertEqual(requests[-1]['cache_salt'], requests[-2]['cache_salt'])
        self.assertEqual(requests[-1]['messages'][1], dict(role='assistant', content=ANSWERS[-2]))
        self.assertLess(sum(p['max_tokens'] for p in requests), 1000)
        for item in call.call_args_list:
            self.assertEqual(item.args[0], 'http://127.0.0.1:8080/v1/chat/completions')
            self.assertGreater(item.kwargs['timeout'], 0)
            self.assertEqual(item.args[1]['model'], 'coding-model')
            self.assertEqual((item.args[1]['seed'], item.args[1]['temperature']), (42, 0))

    @patch('coding_cases.bench.call')
    def test_partial_and_proxy_labels(self, call):
        replies = [fixture(text) for text in ANSWERS]
        replies[0].pop('metrics')
        replies[1]['choices'][0]['finish_reason'] = 'length'
        replies[-1] = fixture('def cost(n): return helper(n)')
        call.side_effect = replies
        data = run('http://localhost:8000/v1/', 'other', lambda _: None)
        self.assertEqual(data['cases'][0]['turns'][0]['ttft_source'], 'prompt_ms_proxy')
        self.assertEqual(data['cases'][1]['status'], 'truncated')
        self.assertEqual((data['correct'], data['unsupported']), (2, 1))

    @patch('coding_cases.bench.call')
    def test_reject_cache_contamination(self, call):
        with self.assertRaises(ValueError):
            run('http://example.org', 'model', lambda _: None)
        call.assert_not_called()
        call.return_value = fixture(ANSWERS[0], cached=10)
        with self.assertRaisesRegex(ValueError, 'reuse'):
            run('http://127.0.0.1:8888', 'model', lambda _: None)


if __name__ == '__main__':
    unittest.main()
