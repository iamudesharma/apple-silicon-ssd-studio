"""Host-only lifecycle tests. No network, Mach services or checkpoints required."""
from collections import deque
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch, Mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import media_guard as guard
import media_server as server


class Installation(unittest.TestCase):
    def test_media_only_install_prepares_worker_lock(self):
        # Exercise the actual launcher in an empty checkout without installing wheels.
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        launcher = root / 'studio.sh'
        launcher.write_bytes((guard.ROOT / 'studio.sh').read_bytes())
        (root / 'uv').symlink_to('/usr/bin/true')
        subprocess.run(['/bin/bash', launcher, 'install'], check=True,
                       env={'PATH': f'{root}:/usr/bin:/bin'})
        lock = root / guard.BASE.relative_to(guard.ROOT) / 'peer.lock'
        with lock.open('a'):
            self.assertTrue(lock.is_file())


class Admission(unittest.TestCase):
    def test_media_caps_and_auto(self):
        for name,n in zip(('low','balanced','performance'),(5,6,8)):
            self.assertEqual(guard.plan('generate',dict(profile=name),10000),n*10**9)
        self.assertEqual(guard.plan('preview',dict(profile='automatic'),4096),5*10**9)
        self.assertEqual(guard.plan('preview',dict(profile='automatic'),16000),8*10**9)
        self.assertEqual(guard.plan('preview',dict(profile='automatic'),7000),5976*2**20)
        with self.assertRaises(MemoryError):
            guard.plan('video',dict(prompt='Sunrise',profile='low',width=512,height=320),9000)
        with self.assertRaises(MemoryError):
            guard.plan('video',dict(prompt='Sunrise',width=4096,height=4096,profile='performance'),16000)
        with self.assertRaises(MemoryError):
            guard.plan('generate',{},4100)

    def test_pressure_swap_compression_disk(self):
        first=dict(available_mib=4400,disk_free=guard.DISK_RESERVE,pressure=1,
                   compressed_mib=4000,swapout_mib=100)
        for field,value in [('available_mib',700),('pressure',2),('disk_free',1),
                            ('compressed_mib',4600),('swapout_mib',101)]:
            with self.subTest(field=field),self.assertRaises(MemoryError):
                guard.check_host({**first,field:value},first,deque([4000]))

    def test_reject_incompatible_or_unsupported_options(self):
        self.assertEqual(server.checked('video', dict(prompt='x', sample_shift=8))['sample_shift'], 8)
        for kind,p in [('preview',{}),('edit',dict(svg='<svg/>',height=-1)),('vectorize',dict(image=8)),
                       ('generate',dict(prompt='x',model='inkling-2-mini')),
                       ('generate',dict(prompt='x',palette=['url(https://bad)'])),
                       ('generate',dict(prompt='x',width=True)),
                       ('video',dict(prompt='x',resident_control=True)),
                       ('video',dict(prompt='x',profile='maximum')),
                       ('video',dict(prompt='x',sample_shift=0)),
                       ('video',dict(prompt='x',frames=4))]:
            with self.subTest(kind=kind,p=p),self.assertRaises(ValueError):
                server.checked(kind,p)


class Jobs(unittest.TestCase):
    def setUp(self):
        root=self.enterContext(tempfile.TemporaryDirectory())
        self.root=Path(root)
        self.router=Mock(stopped=False,lock=threading.Lock(),pending=threading.BoundedSemaphore(2))
        self.router.observe_clock.return_value=1
        self.closed=0
        def unload():
            self.assertTrue(self.router.lock.locked())
            self.closed+=1
        self.router.close.side_effect=unload
        self.assets=self.enterContext(patch('media_server.check_assets'))
        self.enterContext(patch('media_server.shutil.disk_usage',return_value=Mock(free=40*1024**3)))
        self.worker=self.enterContext(patch('media_server.supervise',side_effect=self.complete))
        self.jobs=server.Jobs(self.router,self.root)
        self.addCleanup(self.jobs.close)

    def complete(self,kind,p,root,cancel,progress,metrics):
        self.assertTrue(self.router.lock.locked())
        self.assertTrue(self.closed)
        progress(.5,'half done')
        (root/'worker.log').write_text('private')
        (root/('video.mp4' if kind=='video' else 'art.svg')).touch()
        return {'test':True}

    def submit(self,kind='preview'):
        return self.jobs.submit(kind,dict(prompt='Prompt') if kind=='video' else dict(svg='<svg/>'))['id']

    def wait(self,key,status='completed'):
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            with self.jobs.lock:
                if key not in self.jobs.events:
                    row=self.jobs.snapshot(key)
                    self.assertEqual(row['status'],status,row)
                    return row
            time.sleep(.005)
        self.fail('worker cleanup timeout')

    def test_cancel_queued_overload_and_wake(self):
        with self.router.lock:
            a,b=self.submit(),self.submit()
            with self.assertRaises(BlockingIOError):
                self.submit()
            self.jobs.snapshot(b,cancel=True)
            self.router.observe_clock.return_value=2
        for key in [a,b]:
            self.assertFalse(self.wait(key,'cancelled')['files'])
        self.worker.assert_not_called()
        self.router.close.assert_not_called()
        row=self.wait(self.submit())
        self.assertEqual(list(row['files']),['svg'])

    def test_cancel_running_private_cleanup_and_retry(self):
        running=threading.Event()
        def interrupt(kind,p,root,cancel,progress,metrics):
            (root/'art.svg').write_text('incomplete')
            running.set()
            until=time.monotonic()+2
            while not cancel() and time.monotonic()<until:
                time.sleep(.005)
            raise guard.Interrupted()
        self.worker.side_effect=interrupt
        key=self.submit()
        self.assertTrue(running.wait(1))
        self.jobs.snapshot(key,True)
        self.wait(key,'cancelled')
        self.assertFalse(list((self.root/key).iterdir()))
        self.worker.side_effect=self.complete
        a=self.submit()
        self.wait(a)
        self.assertEqual([p.name for p in (self.root/a).iterdir()],['art.svg'])

    def test_assets_checked_before_model_switch(self):
        self.assets.side_effect=ValueError('missing')
        with self.assertRaises(ValueError):
            self.submit('video')
        self.router.close.assert_not_called()

    def test_recovery_and_expiry(self):
        self.worker.side_effect=RuntimeError('bad model')
        first=self.submit()
        self.assertIn('bad model',self.wait(first,'failed')['error'])
        self.worker.side_effect=self.complete
        second=self.submit()
        self.wait(second)
        with patch.object(server,'HISTORY',1):
            self.wait(self.submit())
        self.assertFalse((self.root/first).exists())
        self.assertTrue((self.root/second/'art.svg').is_file())

    def test_unreleased_group_halts_router(self):
        self.worker.side_effect=guard.UnreleasedWorker('stuck group')
        self.wait(self.submit(),'failed')
        self.assertTrue(self.router.stopped)
        with self.assertRaises(BlockingIOError):
            self.submit()

    def test_eta_only_for_matched_video(self):
        key=self.submit('video')
        self.assertIsNone(self.wait(key)['eta_s'])
        with self.jobs.lock:
            prior=self.jobs.records[key]
            prior['start']-=60
            other=dict(prior,status='running',start=time.monotonic())
            other.pop('end')
            self.jobs.records['current']=other
            self.assertTrue(55<self.jobs.snapshot('current')['eta_s']<65)
            other['shape']=None
            self.assertIsNone(self.jobs.snapshot('current')['eta_s'])


if __name__=='__main__':
    unittest.main()
