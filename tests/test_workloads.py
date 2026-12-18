"""Counters and resource guards for the long GPU benchmarks. No device required."""
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from context_bench import watch_host
from bench import SPEED
from workload_report import summarize, validated
from source_compare import review_numbers


class Workloads(unittest.TestCase):
    def monitor(self, deltas, free_pages=65536):
        proc, stop = Mock(), Mock()
        proc.poll.return_value = None
        stop.is_set.side_effect = [False]*len(deltas)+[True]
        reports = [f"""Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free: {free_pages}.
Pages inactive: 0.
Pages speculative: 0.
File-backed pages: 0.
Swapouts: {x}.
""" for x in deltas]
        data = {}
        with patch('context_bench.subprocess.check_output', side_effect=reports), \
             patch('context_bench.os.sysconf', return_value=16384):
            watch_host(proc, stop, data)
        self.assertEqual(proc.terminate.called, 'guard' in data)
        return data

    def test_nonpersistent_swap(self):
        r = self.monitor([100, 5000, 5000, 11000])
        self.assertNotIn('guard', r)
        self.assertEqual(r['host_swapout_bytes'], 10900*16384)

    def test_continuous_swap(self):
        self.assertIn('guard', self.monitor([0, 4000, 8000, 12000]))

    def test_low_headroom(self):
        self.assertIn('guard', self.monitor([0], 32767))

    def test_source_answers(self):
        for good in ('5,1,1536','**5, 1, 1536**','`5,1,1536`'):
            self.assertTrue(review_numbers(good))
        for bad in ('1,5,1536','5,1,15360','5,1,1536,7','**5,1,1536','answer: 5,1,1536'):
            self.assertFalse(review_numbers(bad))

    def test_recovered_worker_is_not_a_clean_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'peer.json'
            path.write_text('{"metal_cap_M": null, "completed": true}')
            log = path.with_suffix('.log')
            for marker in ('', 'Engine failed', 'Retry · request 20', 'native transport stopped'):
                log.write_text(marker)
                with self.subTest(marker=marker), self.assertRaises(ValueError):
                    validated(path)
            log.write_text('Done · request 20')
            self.assertTrue(validated(path)['completed'])

    def test_no_proposals_in_token_rate(self):
        row = dict(name='cold', payload=dict(messages=[dict(role='user', content=SPEED)],
                   max_tokens=128, seed=42, temperature=0),
                   timings=dict(cache_n=0,predicted_n=128,predicted_ms=10000),
                   speed=dict(decode_steps=127,generation_tps=12.7), wall_s=11.5,ttft_s=1.5,
                   prompt=dict(process_read_bytes=100),
                   decode=dict(process_read_bytes=200,ready_hit_ratio=.8,expert_bytes_issued=2048,route_wait_s=.2),
                   speculative=dict(cycles=29,proposed=144,accepted=98))
        capture = dict(completed=True,runs=[row])
        result = summarize(capture)['cold']
        self.assertEqual(result['emitted_per_cycle'], 127/29)
        self.assertEqual(result['end_to_end_tps'], 128/11.5)
        row['speed']['generation_tps'] = (127+46)/10
        with self.assertRaises(ValueError):
            summarize(capture)

    def test_fallback_steps_do_not_inflate_draft_yield(self):
        row = dict(label='cold',payload=dict(messages=[dict(role='user',content=SPEED)],
                   max_tokens=128,seed=42,temperature=0),wall_s=12,
                   response=dict(choices=[dict(finish_reason='length')],
                      timings=dict(cache_n=0,predicted_n=128,predicted_ms=10000),
                      metrics=dict(speculation=dict(cycles=29,drafted_tokens=109,accepted_draft_tokens=94),
                                   cache=dict(deduplicated_tokens=0),request_latency=dict(ttft_ms=750))),
                   speed=dict(decode_steps=127,generation_tps=12.7))
        for key, n in [('before',0),('after',100)]:
            row[key]=dict(streamed_experts=dict(decode=dict(routed=n,read=n//2,read_bytes=n*100)),
                          model_timing=dict(decode=dict(total_gpu_ms=n)))
        capture=dict(completed=True,metal_cap_M=6144,runs=[row])
        result=summarize(capture)['cold']
        self.assertEqual(result['emitted_per_cycle'],(94+29)/29)
        self.assertEqual(result['generation_tps'],12.7)
        row['speed'].update(decode_steps=123,generation_tps=12.3)
        with self.assertRaises(ValueError):
            summarize(capture)

if __name__ == '__main__':
    unittest.main()
