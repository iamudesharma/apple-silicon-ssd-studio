"""Exercise OpenCode telemetry without a model, network, OpenCode binary or Mac."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import check_opencode as check


def status(model, phase):
    target = check.TARGETS[model]
    experts = dict(experts=target.blocks*target.experts, staging_bytes=438304768 if model=="inkling" else 293601280,
                   decode=dict(routed=20*phase, read=5*phase, read_bytes=9000*phase))
    table = None if model == 'inkling' else dict(table_bytes=11520258048,
                                                decode=dict(unique_rows=10*phase, hit_rows=3*phase))
    return dict(ready=True, maximum_context_tokens=16384, streamed_experts=experts, streamed_table=table,
                instance=dict(id='server', model=target.repo, pid=101), active_requests=[],
                memory_plan=dict(budget=dict(configured_memory_limit_bytes=6000)),
                memory_actual=dict(peak_bytes=5900), thermal_state='nominal', memory_pressure='normal',
                requests=dict(submitted=2*phase, completed=2*phase, timed_out=0, failed=0, cancelled=0),
                model_timing=dict(prefill=dict(total_gpu_ms=250*phase), decode=dict(total_gpu_ms=1500*phase)),
                metrics=dict(decode_output_tokens=42*phase, decode_cycle_ms=2000*phase,
                             prefill_input_tokens=80*phase, prefill_wall_ms=500*phase,
                             accepted_draft_tokens=32*phase),
                latency=dict(http_ttft=dict(sum=.5*phase, count=2*phase)),
                disk=dict(weights_read_bytes=12000*phase), cache=dict(reused_tokens=50*phase))


class OpenCodePeer(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)/'fixture.json'

    def run_check(self, model='qwen4', budget=None, reads=tuple(check.FILES), guard=None, after=None):
        alias = check.TARGETS[model].alias
        argv = ['check_opencode.py', '--peer', '--peer-model', model, '--debug-fixture',
                '--ctx', '16384', '--out', str(self.output)]
        if budget is not None:
            argv.extend(['--thinking-budget', str(budget)])
        peer = Mock()
        peer.wait_for_peer.return_value = [alias]
        peer.family.return_value = {100, 101, 102}
        peer.usage.side_effect = [(100, 200, 1000*n, 300, 50*n) for n in (1,1,1,2,2,2)]

        def measure(proc, result, stop):
            result['samples'] += [[0, 1, 10, 12, 0, 12], [1, 3, 2000, 6000, 800, 7000]]
            result['headroom_mib'] += [2048, 1024]
            result['vm_pages'] += [dict(Swapins=9, Swapouts=10), dict(Swapins=9, Swapouts=13)]
            if guard:
                result['guard'] = guard
            stop.wait(2)

        def fake_client(args, *, stdout, stderr, **kwargs):
            self.assertIn('q4m1/'+alias, args)
            self.assertNotIn('--file', args)
            events = [dict(type='tool_use', part=dict(tool='read', state=dict(
                status='completed', input=dict(filePath=name)))) for name in reads]
            events.append(dict(type='text', part=dict(text='20, 91, return price * quantity')))
            for event in events:
                stdout.write((json.dumps(event)+'\n').encode())
            stderr.write(b'client diagnostics')
            return Mock(returncode=0)

        def launch(cmd, *, stdout, **kwargs):
            self.cmd = cmd
            stdout.write('TTFT of request 1: 312.5 ms: own prefill 300\n'
                         'Done · request 1 · input 1,234 · cached 1,024 · deduplicated 128 · output 21'
                         ' · tools 1·abcdef · TTFT 0.3s · 20.0 tok/s · 3.0 tok/cycle\n'
                         'Done · request 2 · input 1,567 · cached 128 · output 21 · TTFT 0.2s · 20.0 tok/s\n')
            server = Mock(pid=100, returncode=143)
            server.poll.return_value = None
            return server

        peer.measure.side_effect = measure
        with patch.dict(sys.modules, peer_bench=peer), patch.object(sys, 'argv', argv), \
             patch.dict(os.environ, {'PATH':'/bin'}, clear=True), patch('check_opencode.socket.socket') as sock, \
             patch('check_opencode.shutil.which', return_value='/bin/opencode'), \
             patch('check_opencode.subprocess.check_output', side_effect=['1.18.33', '--pure --file']), \
             patch('check_opencode.subprocess.Popen', side_effect=launch), \
             patch('check_opencode.subprocess.run', side_effect=fake_client), \
             patch('check_opencode.call', side_effect=[status(model, 1), after or status(model, 2)]), \
             patch('builtins.print'):
            sock.return_value.__enter__.return_value.getsockname.return_value = ('127.0.0.1', 49152)
            check.check()
        return json.loads(self.output.read_text())

    def test_qwen_whole_family_timings_and_storage(self):
        r = self.run_check()
        self.assertTrue(r['passed'])
        self.assertNotIn('--thinking-budget', self.cmd)
        self.assertEqual(r['completed_reads'], list(check.FILES))
        self.assertEqual(r['peaks']['sum_lifetime_peak_bytes'], 7000)
        self.assertEqual(r['peak_footprint_bytes'], 6000)
        self.assertEqual(r['peak_rss_bytes'], 2000)
        self.assertEqual(r['peak_metal_bytes'], 5900)
        self.assertEqual(r['min_headroom_mib'], 1024)
        self.assertEqual(r['host_swapout_bytes'], 3*r['page_size'])
        self.assertEqual(r['host_swapin_bytes'], 0)
        self.assertEqual(r['timings']['decode_steps'], 40)
        self.assertEqual(r['timings']['generation_tps'], 20)
        self.assertEqual(r['timings']['prefill_tps'], 160)
        self.assertEqual(r['timings']['prefill_gpu_ms'], 250)
        self.assertEqual(r['timings']['decode_gpu_ms'], 1500)
        self.assertEqual(r['timings']['mean_http_ttft_s'], .25)
        self.assertEqual(r['storage']['process_read_bytes'], 3000)
        self.assertEqual(r['storage']['weights_read_bytes'], 12000)
        self.assertEqual(r['storage']['decode']['expert_hit_rate'], .75)
        self.assertEqual(r['storage']['decode']['engram_hit_rate'], .3)
        self.assertEqual(r['request_timings'][0]['ttft_ms'], 312.5)
        self.assertEqual(r['request_timings'][0]['input_tokens'], 1234)
        self.assertEqual(r['request_timings'][0]['reported_generation_tps'], 20)
        self.assertIsNone(r['request_timings'][1]['ttft_ms'])

    def test_inkling_zero_budget_and_real_read_requirement(self):
        r = self.run_check('inkling', 0, reads=('billing.py',))
        self.assertEqual(self.cmd[self.cmd.index('--thinking-budget')+1], '0')
        self.assertEqual(r['model'], 'q4m1/inkling-2-mini')
        self.assertIsNone(r['storage']['decode']['engram_hit_rate'])
        self.assertTrue(r['completed'])
        self.assertFalse(r['passed'])
        self.assertIn('tool_use', (Path(r['diagnostics'])/'events.jsonl').read_text())
        self.assertEqual((Path(r['diagnostics'])/'opencode.log').read_text(), 'client diagnostics')

    def test_guard_invalidates_a_correct_answer(self):
        with self.assertRaises(SystemExit):
            self.run_check(guard='sustained host swap-outs')
        r = json.loads(self.output.read_text())
        self.assertTrue(r['client_passed'])
        self.assertFalse(r['passed'])
        self.assertFalse(r['completed'])

    def test_preserve_raw_client_outcome_when_status_fails(self):
        with self.assertRaises(OSError):
            self.run_check(after=OSError('connection closed'))
        r = json.loads(self.output.read_text())
        self.assertIn('connection closed', r['error'])
        self.assertTrue(r['client_passed'])
        self.assertFalse(r['passed'])
        self.assertIn('before', r)
        self.assertIn('peaks', r)

    def test_cancellation_invalidates_a_recovered_run(self):
        after = status('qwen4', 2)
        after['requests']['cancelled'] = 1
        with self.assertRaises(SystemExit):
            self.run_check(after=after)
        self.assertFalse(json.loads(self.output.read_text())['passed'])

    def test_restarted_or_unlogged_worker_never_passes(self):
        r = self.run_check()
        log = self.output.with_suffix('.log')
        for marker in (' ', 'Engine failed', 'Retry · request 2', 'native transport stopped'):
            with self.subTest(log=marker):
                log.write_text(marker)
                result = r.copy()
                check.finish_peer(result, log)
                self.assertFalse(result['completed'])
                self.assertFalse(result['passed'])

    def test_process_churn_prevents_false_storage_and_cpu_deltas(self):
        r = self.run_check()
        for key in ('process_disk_bytes', 'process_cpu_ns'):
            r['after'][key].pop('101')
        check.peer_totals(r)
        self.assertIsNone(r['timings']['cpu_pct'])
        self.assertIsNone(r['storage']['process_read_bytes'])
        self.assertIsNone(r['storage']['process_read_bytes_per_s'])


if __name__ == '__main__':
    unittest.main()
