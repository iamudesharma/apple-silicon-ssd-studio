"""Offline counter tests. Results archives are deliberately not required."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import inkling_profile as profile


def fixture():
    def sample(multiplier):
        stream = dict(routed=40*multiplier, read=10*multiplier, prefetched=4*multiplier,
                      read_bytes=1200000*multiplier,
                      host_steps=dict(work_ms=dict(total=30*multiplier)))
        return dict(streamed_experts=dict(decode=stream.copy(), prefill=stream.copy()),
                    streamed_table=dict(read_bytes=123*multiplier),
                    disk=dict(weights_read_bytes=2400123*multiplier),
                    model_timing=dict(decode=dict(total_gpu_ms=91*multiplier, total_wall_ms=96*multiplier)),
                    process_cpu_ns={'42':90000000*multiplier},
                    process_disk_bytes={'42':3100000*multiplier},
                    verify_rows='auto')
    return dict(label='synthetic', wall_s=0.15, before=sample(2), after=sample(3),
                response=dict(usage=dict(prompt_tokens=8),
                              metrics=dict(prefill=dict(tokens=8), decode=dict(tokens=4),
                                           speculation=dict(drafted_tokens=3,accepted_draft_tokens=2,cycles=1)),
                              timings=dict(prompt_n=8, prompt_ms=40,predicted_n=5,predicted_ms=100)))


class Profile(unittest.TestCase):
    def test_first_token_and_overlap(self):
        row = fixture()
        d = profile.phase(row, 'decode')
        self.assertEqual(d['tokens'], 4)
        self.assertEqual(profile.phase(row, 'prefill')['tokens'], 8)
        self.assertEqual(d['hits'], 30)
        self.assertEqual(profile.percent(d['prefetched'],d['misses']), '40.0%')
        fields = profile.phase_row('r', d)
        self.assertEqual(fields[2:7], ['40.00','25.00','24.00','22.75','— / 7.50 / —'])
        self.assertEqual(fields[8], '0.30')

    def test_read_bytes_reconcile_without_process_double_count(self):
        row = fixture()
        p, d = (profile.phase(row,k) for k in ('prefill','decode'))
        self.assertEqual(profile.total_weight_check(row,p,d), (2400123,123,True))
        row['after']['disk']['weights_read_bytes'] += 1
        self.assertIs(profile.total_weight_check(row,p,d)[2], False)
        del row['before']['streamed_table']
        self.assertIsNone(profile.total_weight_check(row,p,d)[2])
        row['before']['streamed_table'] = row['after']['streamed_table'] = None
        self.assertEqual(profile.total_weight_check(row,p,d)[1], 0)

    def test_missing_changed_process_and_reset_are_not_zero(self):
        row = fixture()
        row['after']['process_disk_bytes'] = {'43':9900000}
        row['after']['process_cpu_ns'] = {'42':0}
        row['after']['model_timing']['decode']['total_gpu_ms'] = 0
        self.assertIsNone(profile.phase(row,'decode')['gpu'])
        for key in ('process_cpu_ns','process_disk_bytes'):
            self.assertIsNone(profile.process_delta(row['before'],row['after'],key))
        fields, _ = profile.activity('r',row)
        self.assertEqual(fields[2:6],[1,None,'2/3','66.7%'])
        self.assertEqual(fields[7:10],['—']*3)

    def test_optional_batch_count_and_partial_capture(self):
        row = fixture()
        row['before']['scheduler'] = {'decode_batches': 8}
        row['after']['scheduler'] = {'decode_batches': 10}
        bad = copy.deepcopy(row)
        bad['label'] = 'incomplete'
        bad.pop('after')
        data = dict(settings=dict(model='inkling'), runs=[row,bad], completed=False)
        text = profile.render([(Path('partial.json'),data)])
        self.assertIn('Partial', text)
        self.assertIn('R1 incomplete', text)
        self.assertIn('auto | 1 | 2 | 2/3', text)
        self.assertIn('1/1 requests', text)


if __name__ == '__main__':
    unittest.main()
