"""Launcher and prompt checks with no device, model files or network."""
from collections import deque
from contextlib import redirect_stderr
import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))

import dual_bench
from peer_models import TARGETS
import run_peer
import run
import peer_bench


class Dual(unittest.TestCase):
    def options(self, *args):
        with patch.object(sys, 'argv', ['run_peer.py',*args]), patch.dict(os.environ,{},clear=True):
            return run_peer.options()

    def test_defaults(self):
        a=self.options('--model','inkling','--ctx','16384')
        self.assertEqual((a.metal_mib,a.disk_gib,a.kv_format,a.thinking_budget),(8192,0,'bf16',None))
        self.assertEqual(self.options('--ctx','204800').disk_gib,8)
        self.assertEqual(self.options('--ctx','32768').disk_gib,0)
        self.assertEqual(self.options('--thinking-budget','0').thinking_budget,0)
        self.assertEqual(self.options('--metal-mib','11000').metal_mib,9536-1024)
        self.assertEqual(self.options('--model','inkling','--memory-profile','performance',
                                      '--metal-mib','10240','--kv-format','int8').metal_mib,10240)

    def test_isolated_inkling_trial(self):
        sha='d'*64
        self.assertEqual(self.options('--model','inkling','--inkling-trial-sha256',sha).inkling_trial_sha256,sha)
        for key, digest in [('inkling','short'), ('inkling','z'*64), ('qwen4',sha)]:
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                self.options('--model',key,'--inkling-trial-sha256',digest)

    def test_native_verify_defaults_and_control(self):
        def settings(*args):
            with patch.dict(os.environ,{},clear=True):
                o=run.parser().parse_args(args)
                return o.verify_dense,o.queue_depth,o.route_plan
        self.assertEqual(settings('--dflash2'),(124,8,True))
        self.assertEqual(settings('--dflash2','--no-route-plan','--verify-dense','0'),(0,8,False))
        for flags in ((),('--dflash2','--verify-mode','classic'),('--dflash2','--group-experts'),
                      ('--dflash2','--no-verify-mv'),('--dflash2','--no-pipeline')):
            self.assertEqual(settings(*flags),(0,4,False))

    def test_reject_unsupported(self):
        for opts in [('--disk-gib','1'),('--kv-format','nvfp4'),('--ctx','1010001'),
                     ('--thinking-budget','4096'),('--thinking-budget','-1')]:
            with self.subTest(opts=opts),self.assertRaises(SystemExit),redirect_stderr(io.StringIO()):
                self.options('--model','inkling',*opts)

    def test_distinct_staging(self):
        for key,t in TARGETS.items():
            state=dict(instance=dict(model=t.repo),maximum_context_tokens=16384,
                       streamed_experts=dict(staging_bytes=293601280 if key=='qwen4' else 438304768,
                                             experts=t.blocks*t.experts))
            if key=='qwen4':
                with self.assertRaises(ValueError):
                    t.check_ready(state)
                state['streamed_table']=dict(table_bytes=11520258048)
            t.check_ready(state,16384)
            with self.assertRaises(ValueError):
                t.check_ready(state,16385)
            state['streamed_experts']['experts']-=1
            with self.assertRaises(ValueError):
                t.check_ready(state,16384)

    def test_continuous_and_transient_host_pressure(self):
        for readings,stop in [([0,5000,5000,11000],False),([0,4000,8000,12000],True)]:
            samples=deque(maxlen=16)
            values=[n for n in readings for _ in range(5)][:16]
            reports=[f'page size of 16384 bytes\nPages free: 65536.\nPages inactive: 0.\n'
                     f'Pages speculative: 0.\nFile-backed pages: 0.\nSwapouts: {n}.\n' for n in values]
            with patch('run_peer.subprocess.check_output',side_effect=reports),patch('os.sysconf',return_value=16384):
                for _ in range(15):
                    self.assertEqual(run_peer.host_headroom(samples),1024)
                if stop:
                    with self.assertRaisesRegex(SystemExit,'swapping'):
                        run_peer.host_headroom(samples)
                else:
                    self.assertEqual(run_peer.host_headroom(samples),1024)

    def test_count_real_template_and_pad(self):
        def size(text):
            return 131+text.count('Build ')*16+text.count(' x')
        def count(url, data, timeout):
            return dict(input_tokens=size(data['messages'][0]['content']))
        with patch('dual_bench.call',side_effect=count):
            for target in (16384,32768,65536,131072,200000):
                prompt,rows,pad=dual_bench.fit('unused','qwen4',target)
                self.assertEqual(size(prompt),target)
                self.assertEqual(prompt.count('641783'),1)
                self.assertEqual(prompt.partition('BEGIN file billing')[0].count('Build '),rows//2)
                self.assertLess(pad,16)

    def test_stop_a_long_sweep_on_cumulative_swap(self):
        proc=Mock()
        proc.poll.return_value=None
        stop=Mock()
        stop.is_set.side_effect=[False,False,True]
        reports=[f'page size of 16384 bytes\nPages free: 65536.\nPages inactive: 0.\n'
                 f'Pages speculative: 0.\nFile-backed pages: 0.\nSwapouts: {n}.\n' for n in (25,100)]
        data=dict(max_swapout_mib=1,samples=[],headroom_mib=[],vm_pages=[])
        with patch('peer_bench.subprocess.check_output',side_effect=reports), \
             patch('peer_bench.time.monotonic',side_effect=[10,11,12]), \
             patch('peer_bench.family',return_value={1}), \
             patch('peer_bench.usage',return_value=(10,20,0,20)), \
             patch('os.sysconf',return_value=16384):
            peer_bench.measure(proc,data,stop)
        self.assertEqual(data['guard'],'cumulative host swap-out limit')
        proc.terminate.assert_called_once()
