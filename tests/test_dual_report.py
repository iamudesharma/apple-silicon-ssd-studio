"""Offline tests of the matched model comparison report."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from dual_report import load, render, retrieval, status, storage, timings
from coding_cases import CASES


def snapshot(multiplier):
    return dict(process_disk_bytes={'123': multiplier*10**9},
                disk=dict(weights_read_bytes=multiplier*2*10**9,
                          written_by=dict(kv_demotions=multiplier*3*10**6),
                          spilled_kv_read_bytes=multiplier*4*10**6,
                          kv_demotions=multiplier*4, kv_restores=multiplier),
                streamed_experts=dict(decode=dict(routed=multiplier*40, read=multiplier*10)),
                streamed_table=dict(decode=dict(unique_rows=multiplier*8, hit_rows=multiplier*4)),
                memory_actual=dict(peak_bytes=multiplier*10**9),
                memory_pressure='normal' if multiplier == 1 else 'warning', thermal_state='nominal')


def example():
    text = '641783, 20, 91\nreturn qty * price'
    response = dict(choices=[dict(finish_reason='stop', message=dict(content=text))],
                    timings=dict(cache_n=0, predicted_n=21, predicted_ms=1000, prompt_ms=500),
                    usage=dict(prompt_tokens=1024),
                    metrics=dict(prefill=dict(tokens=1024), decode=dict(tokens=20),
                                 request_latency=dict(ttft_ms=510),
                                 speculation=dict(drafted_tokens=47, accepted_draft_tokens=15)))
    return dict(label='context-1024', response=response, prompt_tokens=1024, output_tokens=21,
                wall_s=2, decode_steps=20, before=snapshot(1), after=snapshot(2))


class Report(unittest.TestCase):
    def test_reasoning_can_consume_the_entire_answer(self):
        row = example()
        row.update(label='cold', request={'model':'inkling-2-mini'})
        row['response']['choices'][0]['message'] = dict(content=None, reasoning_content='hidden')
        row['response']['usage'].update(completion_tokens=21, completion_tokens_details={'reasoning_tokens':19})
        report = render({'ink': dict(runs=[row], error='empty SSE')})
        self.assertIn('Requests with reasoning', report)
        self.assertIn('cold | 19 | 21 | 0', report)
        self.assertIn('Partial · empty SSE', report)

    def test_steps_and_wall(self):
        row = example()
        self.assertEqual(timings(row), [1024, 1024, 21, 20, '2048.00', '0.510', '20.00',
                                        '2.00', '10.50', '15/47 (31.9%)', 'stop'])
        row['decode_steps'] = 21
        self.assertEqual(timings(row)[-1], 'invalid counters')
        self.assertIn('Partial', status(dict(completed=True, runs=[row])))
        row['decode_steps'] = 20
        row['response']['timings']['cache_n'] = 2
        self.assertEqual(timings(row)[-1], 'invalid counters')

    def test_disk_and_cache_deltas(self):
        row = example()
        self.assertEqual(storage(row), ['1.00', '0.50', '2.00', '30/40 (75.0%)',
                                        '4/8 (50.0%)', '3.00', '4.00', 4, 1])
        row['after']['process_disk_bytes'] = {'122': 10**9}
        row['after']['streamed_experts']['decode']['read'] = 0
        row['after']['streamed_table'] = None
        metrics = storage(row)
        self.assertEqual(metrics[:2], ['—', '—'])
        self.assertEqual(metrics[3:5], ['—', '—'])

    def test_resources_and_transcript(self):
        d = dict(settings=dict(ctx=4096, lengths=[1024], memory_profile='balanced', kv_format='bf16'),
                 completed=True, model_id='target', runs=[example()], page_size=16384,
                 vm_pages=[dict(Swapins=1, Swapouts=10), dict(Swapins=65, Swapouts=12)],
                 headroom_mib=[2100, 856], sample_fields=['seconds', 'rss_bytes', 'footprint_bytes'],
                 samples=[[0.1, 5*10**9, 7*10**9], [0.2, 6*10**9, 5*10**9]])
        report = render({'trial': d})
        self.assertIn('7.000 | 6.000 | — | 2.000 | 856 | 1.00 | 0.03 | normal, warning', report)
        self.assertIn('context-1024 | 1024 | yes | pass | pass', report)
        d['runs'][0]['response']['usage']['prompt_tokens'] = 1025
        self.assertIn('length mismatch', status(d))

    def test_two_line_check(self):
        self.assertEqual(retrieval('**641783, 20, 91**\n`return (price * qty)`'), (True, True))
        self.assertEqual(retrieval('641783,20,910\nreturn price * qty'), (False, True))
        self.assertEqual(retrieval('641783,20,91\nreturn price + qty'), (True, False))
        self.assertEqual(retrieval('641783,20,91\nreturn price * qty\n'), (True, True))
        self.assertEqual(retrieval('641783,20,91\nreturn price * qty; another()'), (True, False))
        self.assertEqual(retrieval(''), (False, False))

    def test_coding_followup(self):
        first = example()
        first.pop('label')
        first.update(status='pass', passed=True)
        second = example()
        second.pop('label')
        second.update(status='incorrect', passed=False,
                      checks=[dict(args=[50], actual=90, expected=100, passed=False)])
        second['response']['metrics']['prefill']['tokens'] = 128
        second['response']['timings']['cache_n'] = 896
        for turn, task in zip((first, second), CASES['tariff_revision']):
            turn.update(payload=dict(messages=[dict(role='user', content=task.prompt)]))
            turn['response']['choices'][0]['message']['content'] = (
                'def cost(n): return 4*min(20,max(0,n-3))+2*max(0,n-23)')
        data = dict(completed=False, coding=dict(cases=[dict(name='tariff_revision',
                         turns=[first, second], passed=False)]), error='empty SSE')
        report = render({'sample':data})
        self.assertIn('pass / incorrect | fail | —', report)
        self.assertIn('tariff_revision 2 | 1024 | 128 | 21 | 20 | 256.00', report)
        self.assertIn('expected 120, got 132', report)
        self.assertNotIn('expected 100, got 90', report)

    def test_saved_verdict_is_regraded_from_text(self):
        raw = example()
        raw['payload'] = dict(messages=[dict(role='user', content=CASES['pagination_bug'][0].prompt)])
        raw['response']['choices'][0]['message']['content'] = (
            'def pages(total, size):\n    if size<=0: raise ValueError("size")\n    return -(-total//size)')
        raw.update(status='unsupported', passed=False)
        case = dict(name='pagination_bug', turns=[raw], passed=False)
        data = dict(coding=dict(correct=0, cases=[case]))
        original = json.dumps(data)
        text = render({'capture': data})
        self.assertIn('changed from 0/1 to 1/1', text)
        self.assertIn('1/1 | pass', text)
        self.assertEqual(json.dumps(data), original)

    def test_missing_samples_and_interruption(self):
        d = dict(completed=True, guard='memory | guard', engine_restarts=1,
                 settings=dict(lengths=[1024]), runs=[])
        report = render({'A': d})
        self.assertIn('Partial', report)
        self.assertIn('memory &#124; guard', report)
        self.assertIn('missing context-1024', report)
        self.assertNotIn('Per-request throughput', report)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'bad.json'
            path.write_text('{')
            self.assertIn('invalid JSON', status(load(path)))
            path.write_text(json.dumps(dict(completed=False, error='timed out')))
            path.with_suffix('.log').write_text('6912 MiB Metal, automatic expert cache\n'
                                               '--max-context 16384 exceeds the 4593 tokens')
            self.assertIn('16384 tokens requested, 4593 available', status(load(path)))
            self.assertEqual(load(path)['logged_metal_mib'], 6912)


if __name__ == '__main__':
    unittest.main()
