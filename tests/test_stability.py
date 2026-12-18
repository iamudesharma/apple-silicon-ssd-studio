"""Launcher protections without live workers, disk caches or memory pressure."""
from collections import deque
from contextlib import redirect_stderr
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import budgets
import peer_bench
import peer_manifest
import run_peer
import switch
from peer_models import TARGETS, safe_context


def report(out=0, compression=0):
    return (f'page size of 16384 bytes\nPages free: 65536.\nPages inactive: 0.\n'
            f'Pages speculative: 0.\nFile-backed pages: 0.\nSwapouts: {out}.\n'
            f'Pages occupied by compressor: {compression*64}.\n')


class Protection(unittest.TestCase):
    def test_launch_waits_for_two_good_samples_and_aborts_on_lost_parent(self):
        with patch('run_peer.os.getppid',return_value=5),patch('run_peer.time.sleep'), \
                patch('run_peer.pressure_high',return_value=False), \
                patch('run_peer.available_mib',side_effect=[6700,6000,6700,6800]) as read:
            run_peer.after_verification(5,6656)
            self.assertEqual(read.call_count,4)
            with self.assertRaisesRegex(SystemExit,'Parent'):
                run_peer.after_verification(4,6656)
        with patch('run_peer.time.monotonic',side_effect=[0,1,17]),patch('run_peer.time.sleep'), \
             patch('run_peer.os.getppid',return_value=5),patch('run_peer.pressure_high',return_value=True), \
             self.assertRaisesRegex(SystemExit,'pressure'):
            run_peer.after_verification(5,6656)

    def test_swap_burst_and_reset(self):
        for start,current in [(0,384*64),(2000,100)]:
            with patch('subprocess.check_output',return_value=report(current)), \
                    patch('os.sysconf',return_value=16384),self.assertRaisesRegex(SystemExit,'swap'):
                run_peer.host_headroom(deque([start],maxlen=16))

    def test_compressor_growth_and_malformed_counters(self):
        for reading in (report(compression=4250),'Swapouts: 0.\n'):
            with patch('subprocess.check_output',return_value=reading), \
                    patch('os.sysconf',return_value=16384),self.assertRaisesRegex(SystemExit,'compress'):
                run_peer.host_headroom(deque(maxlen=16),deque([3500,3650,3750],maxlen=16))

    def test_failed_sampling_is_fatal(self):
        proc=Mock()
        row={}
        with patch('peer_bench._measure',side_effect=ValueError('no counters')):
            peer_bench.measure(proc,row,None)
        proc.terminate.assert_called_once()
        self.assertIn('no counters',row['guard'])

    def test_previous_low_headroom_failure_is_refused_before_launch(self):
        args=SimpleNamespace(model='qwen4')
        with TemporaryDirectory() as temp,patch('prepare_peer.BASE',Path(temp)), \
             patch('run_peer.usage',return_value=(1,1,1,1)),patch('run_peer.available_mib',return_value=4700), \
             patch('prepare_peer.verify') as verify,patch('subprocess.Popen') as launch, \
             self.assertRaisesRegex(SystemExit,'6656'):
            run_peer.run(args)
        launch.assert_not_called()
        verify.assert_not_called()

    def test_context_limits_require_explicit_format_and_build(self):
        self.assertEqual([safe_context(*settings) for settings in [
            ('inkling','bf16'),('inkling','int8'),('inkling','int8','1'*64),
            ('inkling','bf16','1'*64),('qwen4','bf16')]], [16384,66560,135168,16384,204800])
        for name,ctx,expected in [('inkling',204800,9800),('inkling',135168,9400),
                                  ('inkling',66560,8192),('qwen4',204800,8960)]:
            self.assertEqual(run_peer.launch_floor(SimpleNamespace(model=name,ctx=ctx)),expected)
        for flags in (['--inkling-ctx','16385'],['--inkling-ctx','200001','--inkling-kv-format','int8'],
                      ['--disk-gib','2'],['--persistent-cache','--disk-gib','0'],['--memory-mib','600']):
            with patch.dict(os.environ,{},clear=True),redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                switch.configure(flags)

    def test_refused_worker_explains_low_headroom(self):
        with patch('switch.ephemeral_port',return_value=4321),patch('switch.subprocess.Popen'), \
             patch('budgets.available_mib',return_value=3500):
            worker=switch.Worker(TARGETS['inkling'].alias,16384,'balanced')
            worker.proc.poll.return_value=1
            with self.assertRaisesRegex(RuntimeError,'7424 MiB.*3500 MiB'):
                worker.check()

    def test_profile_overrides_and_custom_limits_forwarded(self):
        with TemporaryDirectory() as temp,patch.dict(os.environ,{},clear=True):
            config=Path(temp)/'profile.toml'
            config.write_text('[memory]\nprofile="performance"\nmemory_mib=7100\n')
            env={'Q4_CONFIG':str(config)}
            with patch.dict(os.environ,env):
                _,proxy=switch.configure(['--persistent-cache','--verify-rows','all'])
                for alias in switch.MODELS:
                    opts=proxy.options[alias]
                    self.assertEqual(opts['memory_mib'],7100)
                    self.assertEqual(opts['disk_gib'],8)
                    self.assertEqual(opts['verify_rows'],'all')
                _,proxy=switch.configure(['--memory-profile','balanced'])
                self.assertEqual(proxy.profile,'balanced')
                self.assertEqual(proxy.options,{})
            with patch.dict(os.environ,{'Q4_MEMORY_PROFILE':'performance','Q4_MEMORY_MIB':str(budgets.LIMITS['low'])}):
                _,proxy=switch.configure([])
                for alias in switch.MODELS:
                    self.assertEqual(proxy.options[alias]['memory_mib'],budgets.LIMITS['low'])
            with patch.dict(os.environ,{'Q4_MEMORY_PROFILE':'automatic','Q4_MEMORY_MIB':'9000',
                                        'Q4_METAL_MIB':'6000'}),patch('budgets.available_mib',return_value=4500):
                _,proxy=switch.configure(['--inkling-metal-mib','7000'])
                self.assertEqual(proxy.profile,'automatic')
                for alias,key in switch.MODELS.items():
                    self.assertEqual(proxy.options[alias]['memory_mib'],9000)
                    self.assertEqual(proxy.options[alias]['metal_mib'],7000 if key=='inkling' else 6000)


class PrivateCache(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()
        self.cache=self.root/'new'

    def test_directory_permissions_marker_and_reopening(self):
        root=run_peer.private_cache(self.cache)
        self.assertEqual(root.stat().st_mode & 0o777,0o700)
        self.assertEqual(root,run_peer.private_cache(root))
        path=root/'slot'
        path.touch(mode=0o600)
        path.chmod(0o644)
        with self.assertRaises(ValueError):
            run_peer.private_cache(root)
        path.chmod(0o600)
        os.link(path,self.root/'outside')
        with self.assertRaises(ValueError):
            run_peer.private_cache(root)

    def test_wrong_paths(self):
        linked=self.root/'link'
        linked.symlink_to(self.root,target_is_directory=True)
        self.cache.mkdir(mode=0o700)
        (self.cache/'unrelated').touch()
        with patch('run_peer.BASE',self.root):
            for path in (linked/'nested',self.cache,self.root/'peer-metadata',self.root/'peer-metadata'/'a'):
                with self.assertRaises(ValueError):
                    run_peer.private_cache(path)
        self.assertFalse((self.root/'nested').exists())

    def test_metadata_detects_missing_digest_and_stale_file(self):
        path=self.root/'tiny.gguf'
        path.write_bytes(b'hello')
        info=path.stat()
        target=SimpleNamespace(key='inkling',files=[(path.name,5,'abc')])
        file=dict(path=str(path),bytes=5,digest='abc',mtime_ns=info.st_mtime_ns,ctime_ns=info.st_ctime_ns)
        record=dict(files={'target/test':file})
        peer_manifest.check_record(record,target,path)
        for bad in (dict(files={}),dict(files={'target/x':dict(file,digest='other')}),
                    dict(files={'target/x':dict(file,mtime_ns=0)}),
                    dict(files={'target/a':file,'target/b':file})):
            with self.assertRaises(ValueError):
                peer_manifest.check_record(bad,target,path)

    def test_inkling_staging_is_exact(self):
        target=TARGETS['inkling']
        status=dict(instance=dict(model=target.repo),streamed_experts=dict(experts=3072,staging_bytes=1))
        with self.assertRaisesRegex(ValueError,'staging'):
            target.check_ready(status)


if __name__=='__main__':
    unittest.main()
