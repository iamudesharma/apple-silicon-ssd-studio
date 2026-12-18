"""Launcher-only tests. No model files or native build required."""
from contextlib import redirect_stderr
from io import BytesIO, StringIO
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, mock_open, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import budgets
import run


def parse(*options, **env):
    with patch.dict(os.environ, env, clear=True):
        return run.parser().parse_args(options)


class Budgets(unittest.TestCase):
    def test_named_limits(self):
        self.assertEqual(parse().memory_profile, 'balanced')
        for name, gb, expected, cache in [('low', 8, 7629, 4096), ('balanced', 10, 9536, 6976),
                                          ('performance', 12, 11444, 8884), ('maximum', 13, 12397, 9837)]:
            with self.subTest(profile=name):
                args = parse('--memory-profile', name)
                self.assertEqual((args.memory_mib, args.cache_mib), (expected, cache))
                if gb:
                    self.assertLessEqual(expected * 2**20, gb * 10**9)
                    self.assertGreater((expected + 1) * 2**20, gb * 10**9)

    def test_explicit_benchmark_options(self):
        args = parse('--memory-mib', '6144', '--profile', '--prefetch', '0',
                     Q4_MEMORY_PROFILE='performance', Q4_MEMORY_MIB='10500')
        self.assertEqual((args.memory_mib, args.cache_mib, args.profile, args.prefetch),
                         (6144, 4096, True, 0))
        self.assertEqual(parse('--memory-mib', '6656').cache_mib, 4096)
        self.assertEqual(parse('--memory-mib', '6144', '--cache-mib', '2048').cache_mib, 2048)

    def test_config_and_priorities(self):
        example = ROOT / 'examples/profiles.toml'
        self.assertEqual(parse('--config', str(example), Q4_CONFIG='missing').memory_mib, 9536)
        config = b'[memory]\nprofile="low"\ncache_mib=3000\n'
        with patch.object(Path, 'open', side_effect=lambda *a, **kw: BytesIO(config)):
            source = dict(Q4_CONFIG='example.toml')
            args = parse(**source)
            self.assertEqual((args.memory_mib, args.cache_mib), (7629, 3000))
            source.update(Q4_MEMORY_PROFILE='performance', Q4_CACHE_MIB='5500')
            args = parse(**source)
            self.assertEqual((args.memory_mib, args.cache_mib), (11444, 5500))
            args = parse('--memory-profile', 'balanced', '--cache-mib', '5000',
                         Q4_MEMORY_MIB='6000', **source)
            self.assertEqual((args.memory_mib, args.cache_mib), (9536, 5000))
        self.assertEqual(parse(Q4_MEMORY_MIB='6144').cache_mib, 4096)

    def test_cap_enforcement(self):
        args = parse('--memory-profile', 'low', '--memory-mib', '11444', '--cache-mib', '12000')
        self.assertEqual((args.memory_mib, args.cache_mib), (7629, 7629))
        with redirect_stderr(StringIO()):
            for args in [('--memory-mib', '12398'), ('--cache-mib', '12398'),
                         ('--memory-mib', '511'), ('--cache-mib', '0')]:
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    parse(*args)
            with self.assertRaises(SystemExit):
                parse(Q4_MEMORY_PROFILE='fast')
            with self.assertRaises(SystemExit):
                parse(Q4_MEMORY_MIB='12398')
            for entry in (b'memory_mib=true', b'cache_mib=3.5', b'memory_mb=6000', b'invalid'):
                with patch.object(Path, 'open', return_value=BytesIO(b'[memory]\n' + entry)):
                    with self.subTest(entry=entry), self.assertRaises(SystemExit):
                        parse('--config', 'invalid.toml')

    def test_peer_ceiling_precedence(self):
        import run_peer
        def peer(*args, **env):
            with patch.dict(os.environ,env,clear=True), patch.object(sys,'argv',['run_peer.py',*args]):
                return run_peer.options()
        self.assertEqual(peer().metal_mib,6144)
        self.assertEqual(peer('--memory-profile','low').metal_mib,6144)
        self.assertEqual(peer('--metal-mib','11000').metal_mib,9536-1024)
        with patch.object(Path,'open',side_effect=lambda *a,**kw: BytesIO(b'[memory]\nmetal_mib=6000\n')):
            self.assertEqual(peer(Q4_CONFIG='limits.toml').metal_mib,6000)
            self.assertEqual(peer(Q4_CONFIG='limits.toml',Q4_METAL_MIB='6123').metal_mib,6123)
            self.assertEqual(peer('--metal-mib','6321',Q4_CONFIG='limits.toml',Q4_METAL_MIB='6123').metal_mib,6321)

    def test_release_uses_owned_idle_instance(self):
        import run_peer
        status = dict(ready=True, active_requests=[], weights={'released':False},
                      instance={'pid':21,'model':run_peer.ID})
        for change in [dict(active_requests=[1]),dict(ready=False),dict(weights={'released':True}),
                       dict(instance={'pid':25,'model':run_peer.ID}),dict(instance={'pid':21,'model':'other'})]:
            with self.subTest(change=change),patch.object(run_peer,'call',return_value=status|change) as call:
                run_peer.release(7777,{21})
                self.assertEqual(call.call_count,1)
        with patch.object(run_peer,'call',side_effect=[status,{'released':True}]) as call, redirect_stderr(StringIO()):
            run_peer.release(7777,{21})
            self.assertEqual(call.call_args.args,('http://127.0.0.1:7777/v1/memory/release',{}))

    def test_reclaimable_pages(self):
        report = '''Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:        640.
Pages inactive:    6400.
Pages speculative: 128.
Pages purgeable:   256.
File-backed pages: 8192.
'''
        self.assertEqual(budgets.reclaimable_mib(report), 112)
        self.assertEqual(budgets.reclaimable_mib(report.replace('8192.', '640.')), 20)
        self.assertIsNone(budgets.reclaimable_mib('invalid'))
        self.assertIsNone(budgets.reclaimable_mib(report.replace('Pages free', 'Unknown')))

    def test_pressure_override(self):
        with patch.object(budgets,'available_mib',return_value=14000),patch.object(budgets,'pressure_high',return_value=True):
            self.assertEqual(parse('--memory-profile','automatic').resolved_memory_profile,'low')

    @patch.object(budgets,'pressure_high',return_value=False)
    def test_automatic_headroom(self,pressure):
        for available, profile in [(None, 'low'), (100, 'low'), (10559, 'low'),
                                   (10560, 'balanced'), (12467, 'balanced'), (12468, 'performance'),
                                   (13420, 'performance'), (13421, 'maximum')]:
            with self.subTest(available=available), patch.object(budgets, 'available_mib', return_value=available):
                args = parse('--memory-profile', 'automatic')
                self.assertEqual(args.memory_profile, 'automatic')
                self.assertEqual(args.resolved_memory_profile, profile)
                self.assertEqual(args.memory_mib, budgets.LIMITS[profile])

    def test_native_command_environment(self):
        args = parse('--model', 'sample.gguf', '--dflash2', '--profile', '--memory-profile', 'maximum')
        fake = ({'general.architecture': (None, b'qwen4exp')}, {'blk.39.ffn_gate_exps.weight'}, None)
        with (patch.object(Path, 'is_file', return_value=True),
              patch.object(Path, 'stat', return_value=Mock(st_size=run.DRAFT[1])),
              patch.object(Path, 'open', mock_open()),
              patch.object(run, 'header', return_value=fake),
              patch.object(run.hashlib, 'file_digest') as digest):
            digest.return_value.hexdigest.return_value = run.DRAFT[2]
            command, env = run.command(args, benchmark=True)
        self.assertIn('draft-dflash2', command)
        self.assertEqual(env['Q4_MEMORY_MIB'], '12397')
        self.assertEqual(env['Q4_CACHE_MIB'], '9837')
        self.assertEqual(env['Q4_PROFILE'], '1')
        self.assertEqual(env['Q4_STATS'], '1')


if __name__ == '__main__':
    unittest.main()
