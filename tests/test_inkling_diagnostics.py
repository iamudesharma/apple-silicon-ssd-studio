"""Offline checks for the opt-in Inkling probe. No engine, weights or compiler required."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import inkling_diagnostics as probe


def sample(**changes):
    fields = dict(sequence=1, phase='decode', loads=47, routed=58, misses=15, evictions=12,
                  repeated=20, repeat_misses=4, rereads=1, staged=15, demand_bytes=550,
                  source_bytes=980, demand_ns=800000, await_ns=100000, retire_ns=6000,
                  wall_ns=7000000, gpu_ns=6000000, draft_ns=1000000, target_ns=4500000,
                  commit_ns=-1, gaps_ns=700000, split_ns=500000, rows=6, accepted=2, retained=3)
    fields.update(changes)
    return '10:11:12 INKPROBE1 ' + ' '.join(str(fields[k]) for k in probe.FIELDS)


class DiagnosticTests(unittest.TestCase):
    def test_separates_phases_and_constrained_commit(self):
        prefill = sample(phase='prefill', loads=10, repeated=0, repeat_misses=0, rereads=0,
                         draft_ns=-1, target_ns=-1, split_ns=-1, rows=0, retained=0, accepted=0)
        constrained = sample(sequence=4, phase='constrained', commit_ns=500000, split_ns=-1, gaps_ns=-1)
        out = probe.summarize(['unrelated server log', prefill, sample(sequence=2),
                               sample(sequence=3, draft_ns=3000000, gpu_ns=8000000, wall_ns=9000000),
                               constrained])
        self.assertIsNone(out['prefill']['draft_ms_per_command'])
        decode = out['decode']
        self.assertEqual(decode['commands'], 2)
        self.assertEqual(decode['rows'], 12)
        self.assertEqual(decode['rereads'], 2)
        self.assertEqual(decode['repeat_misses'], 8)
        self.assertEqual(decode['demand_ms_per_command'], .8)
        self.assertEqual(decode['draft_ms_per_command'], 2)
        self.assertEqual(decode['target_ms_per_command'], 4.5)
        self.assertEqual(decode['split_ms_per_command'], .5)
        self.assertEqual(decode['gaps_ms_per_command'], .7)
        self.assertIsNone(decode['commit_ms_per_command'])
        self.assertEqual(out['constrained']['commit_ms_per_command'], .5)
        self.assertIsNone(out['constrained']['gaps_ms_per_command'])

    def test_missing_timestamps_are_not_averaged_as_zero(self):
        group = probe.summarize([sample(), sample(sequence=2, draft_ns=-1, target_ns=-1, split_ns=-1)])['decode']
        self.assertIsNone(group['draft_ms_per_command'])
        self.assertIsNone(group['target_ms_per_command'])
        self.assertIsNone(group['split_ms_per_command'])

    def test_missing_duplicate_invalid_or_capped_logs_rejected(self):
        for lines in [[], ['ordinary worker'], [sample(sequence=2)], [sample(), sample()],
                      [sample(), 'INKPROBE1 capped'], [sample()[:-2]], [sample() + ' 7'],
                      [sample(phase='other')], [sample(loads=48)], [sample(draft_ns=-2)],
                      [sample(demand_bytes=1200)], [sample(rereads=5)], [sample(staged=16)],
                      [sample(accepted=4)], [sample(retained=0)], [sample(demand_ns=-1)]]:
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                probe.summarize(lines)

    def test_run_scope(self):
        allowed = dict(model='inkling', inkling_trial_sha256='a' * 64, disk_gib=0, persistent_cache=False,
                       ctx=16384, allow_untested_context=False)
        probe.require_short_trial(SimpleNamespace(**allowed))
        for changes in [dict(model='qwen4'), dict(inkling_trial_sha256=None), dict(ctx=16385),
                        dict(allow_untested_context=True), dict(persistent_cache=True), dict(disk_gib=1)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                probe.require_short_trial(SimpleNamespace(**(allowed | changes)))

    def test_cli_selects_only_diagnostic_tree_then_restores_builder(self):
        original = probe.trial.TRIAL, probe.trial.patched_sources
        args = SimpleNamespace(model='inkling', inkling_trial_sha256='a' * 64, disk_gib=0,
                               persistent_cache=False, ctx=16384, allow_untested_context=False)

        def inspect_only(received):
            self.assertIs(received, args)
            self.assertEqual(probe.trial.TRIAL, probe.ROOT)
            self.assertIs(probe.trial.patched_sources, probe.diagnostic_sources)
            raise RuntimeError('synthetic launch refusal')

        fake = SimpleNamespace(options=lambda: args, run=inspect_only)
        with patch.dict(sys.modules, {'run_peer': fake}), patch.object(sys, 'argv', ['probe', '--run']):
            with self.assertRaisesRegex(RuntimeError, 'synthetic launch refusal'):
                probe.main()
        self.assertEqual((probe.trial.TRIAL, probe.trial.patched_sources), original)

    def test_reconcile_requires_complete_request(self):
        zero = dict(loads=0, routed=0, read=0, read_bytes=0)
        end = dict(loads=47, routed=58, read=15, read_bytes=980)
        row = dict(before=dict(streamed_experts=dict(prefill=zero, decode=zero)),
                   after=dict(streamed_experts=dict(prefill=zero, decode=end)),
                   response=dict(timings=dict(predicted_n=4, predicted_ms=22)))
        groups = probe.summarize([sample()])
        self.assertEqual(probe.reconcile(groups, [row])['emitted_decode_tokens'], 3)
        with self.assertRaises(ValueError):
            probe.reconcile(groups, [row, row])
        end['read_bytes'] += 5
        with self.assertRaises(ValueError):
            probe.reconcile(groups, [row])
        end['read'] = -1
        with self.assertRaises(ValueError):
            probe.reconcile(groups, [row])

    def test_warmup_is_a_checked_prefix_not_a_fixed_number_of_records(self):
        counters=dict(loads=47,routed=58,read=15,read_bytes=980)
        start=dict(prefill=dict(counters),decode=dict(counters))
        log=[sample(phase='prefill'),sample(sequence=2),sample(sequence=3)]
        self.assertEqual(probe.summarize(log,warmup=start),probe.summarize([sample()]))
        for key in counters:
            wrong=dict(start,decode=dict(counters,**{key:counters[key]+1}))
            with self.assertRaises(ValueError):
                probe.summarize(log,warmup=wrong)
        with self.assertRaises(ValueError):
            probe.summarize(log[1:],warmup=start)

    def test_refuses_ambiguous_patch_and_source_drift(self):
        for data in [b'missing', b'a a']:
            with self.assertRaises(ValueError):
                probe.insert({'runtime/path': data}, 'path', 'a', 'b')
        with patch.object(probe, 'one_chunk_sources', return_value=({}, [], probe.BASE_ID)):
            with self.assertRaises(ValueError):
                probe.diagnostic_sources()

    @unittest.skipUnless((probe.trial.SOURCE / 'runtime').is_dir(), 'no pinned source checkout')
    def test_instrumentation_keeps_shaders_and_builder_unchanged(self):
        files, units, original = probe.trial.patched_sources()
        modified, new_units, digest = probe.diagnostic_sources()
        self.assertEqual(original, probe.BASE_ID)
        self.assertNotEqual(probe.ROOT, probe.trial.TRIAL)
        self.assertEqual(units, new_units)
        self.assertNotEqual(original, digest)
        self.assertEqual(files.keys(), modified.keys())
        self.assertEqual({f for f in files if files[f] != modified[f]}, {
            'runtime/metal/MetalBackend.mm', 'runtime/metal/MetalBackend.hpp',
            'runtime/model/ExpertStore.cpp', 'runtime/model/ExpertStore.hpp', 'runtime/model/Runtime.cpp'})
        self.assertEqual(probe.trial.identity(modified), digest)


if __name__ == '__main__':
    unittest.main()
