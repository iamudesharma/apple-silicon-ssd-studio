"""Test the lab boundary without downloading a checkpoint or opening a socket."""
import base64
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import media_arrow_bench as probe
import media_server as studio
import media_guard as guard


class IsolatedProbe(unittest.TestCase):
    def test_normal_studio_cannot_select_probe_or_worker(self):
        self.assertEqual(studio.MODELS['vectorize'], ['vtracer'])
        for option in (dict(model=probe.ID),dict(model=guard.ANIONEX_ID),dict(model=probe.STREAM_ID),
                       dict(worker_program='probe'), dict(min_available_mib=0)):
            with self.assertRaises(ValueError):
                studio.checked('vectorize',dict(image='data:image/png;base64,AA==', **option))

    def test_opt_in_preserves_default_and_excludes_vtracer_instructions(self):
        with patch.dict(studio.MODELS,vectorize=['vtracer']), patch.object(studio,'check_assets'):
            studio.enable_anionex()
            studio.enable_anionex()
            self.assertEqual(studio.MODELS['vectorize'],['vtracer',guard.ANIONEX_ID])
            p=dict(model=guard.ANIONEX_ID,image='x')
            self.assertEqual(studio.checked('vectorize',p),p)
            for opt in (dict(simplify=True),dict(prompt='redraw'),dict(palette=['#000000'])):
                with self.assertRaisesRegex(ValueError,'image-only'):
                    studio.checked('vectorize',dict(p,**opt))
            import media_anionex
            with self.assertRaises(MemoryError):
                guard.plan('vectorize',p,media_anionex.ADMISSION-1)
            for profile,cap in guard.LIMITS.items():
                self.assertEqual(guard.plan('vectorize',dict(p,profile=profile),
                                             media_anionex.ADMISSION),cap)

    def test_probe_rejects_other_inputs_and_instructions(self):
        url='data:image/png;base64,'+base64.b64encode(b'not the fixture').decode()
        with self.assertRaises(ValueError):
            probe.check_image(dict(image=url))
        with patch.object(probe,'SHA',probe.hashlib.sha256(b'not the fixture').hexdigest()):
            with self.assertRaises(ValueError):
                probe.check_image(dict(image=url,prompt='redraw'))

    def test_preflight_never_bypasses_guard(self):
        good=dict(available_mib=probe.ADMISSION, pressure=1, compressed_mib=1000,
                  disk_free=guard.DISK_RESERVE,swapout_mib=0)
        for field,value in [('pressure',2),('disk_free',guard.DISK_RESERVE-1),
                            ('available_mib',probe.ADMISSION-1)]:
            with self.subTest(field=field),patch.object(guard,'host',return_value={**good,field:value}):
                with self.assertRaises(MemoryError):
                    probe.wait_for_memory(probe.ADMISSION,0)
        with patch.object(guard,'host',return_value=good):
            self.assertEqual(probe.wait_for_memory(probe.ADMISSION,0),good)

    def test_recheck_admission_under_exclusive_lock(self):
        state=dict(available_mib=probe.ADMISSION-1,pressure=1,compressed_mib=1000,
                   disk_free=guard.DISK_RESERVE,swapout_mib=0)
        with tempfile.TemporaryDirectory() as folder, patch.object(guard,'BASE',Path(folder)), \
             patch.object(guard,'check_assets'),patch.object(guard,'host',return_value=state), \
             patch.object(guard.subprocess,'Popen') as popen:
            with self.assertRaisesRegex(MemoryError,'isolated worker'):
                guard.supervise('vectorize',{},Path(folder),lambda:False,None,{},
                                min_available_mib=probe.ADMISSION)
            popen.assert_not_called()

    def test_cleanup_failure_keeps_guard_closed_and_records_diagnosis(self):
        state=dict(available_mib=7000,pressure=1,compressed_mib=1000,
                   disk_free=guard.DISK_RESERVE,swapout_mib=0)
        metrics={}
        with tempfile.TemporaryDirectory() as folder, patch.object(guard,'BASE',Path(folder)), \
             patch.object(guard,'check_assets'),patch.object(guard,'host',return_value=state), \
             patch.object(guard,'io_counters',return_value=None), \
             patch.object(guard.subprocess,'Popen') as popen, \
             patch.object(guard,'stop_group',side_effect=PermissionError('simulated stop failure')):
            popen.return_value.pid=42
            calls=iter((False,True))
            with self.assertRaises(guard.UnreleasedWorker):
                guard.supervise('vectorize',{},Path(folder),lambda:next(calls),None,metrics)
        self.assertFalse(metrics['process_group_released'])
        self.assertIn('simulated stop failure',metrics['cleanup_error'])
