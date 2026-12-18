"""Synthetic byte fixtures only. No servers, real caches or GGUFs."""
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import cache_damage as damage


NS = '1234567890abcdef' * 2
STRIDE = 16384


def fixture(base):
    root = base / 'stability-synthetic'
    folder = root / NS
    root.mkdir(mode=0o700)
    folder.mkdir(mode=0o700)
    (root / damage.MARKER).touch(mode=0o600)
    for name in damage.FILES:
        (folder / name).touch(mode=0o600)
    (folder/'kv.slots').write_bytes(b'artificial KV')
    header = bytearray(struct.pack('<8sIIQII', b'SPLASHSF', 1, 24, STRIDE, 32, 0) + NS.encode())
    struct.pack_into('<I', header, 28, damage.crc32c(header))
    records = bytearray(header.ljust(4096,b'\0'))
    payloads = bytearray()
    for index, payload in enumerate((b'A'*70, b'', b'B'*4096)):
        if payload:
            record = struct.pack('<IIQQQII', 0x53524543, damage.crc32c(payload), len(payload),
                                 index+1, 0, (index+1)*2048, 1)
            record += struct.pack('<I', damage.crc32c(record))
        else:
            record = b''
        records.extend(record.ljust(64,b'\0'))
        payloads.extend(payload.ljust(STRIDE,b'\0'))
    (folder / 'state.records').write_bytes(records)
    (folder / 'state.slots').write_bytes(payloads)
    return root


class CacheDamage(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.base = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        stack.enter_context(patch.object(damage, 'BASE', self.base))
        stack.enter_context(patch.object(damage.shutil, 'disk_usage')).return_value.free = 32*1024**3
        self.source = fixture(self.base)

    def test_crc_and_copy_only(self):
        self.assertEqual(damage.crc32c(b'56789', damage.crc32c(b'1234')), 0xe3069283)
        content = {p.name:p.read_bytes() for p in (self.source / NS).iterdir()}
        self.assertEqual(damage.inspect(self.source)['state_slots'], 2)
        with damage.damaged_copy(self.source) as (copy, evidence):
            self.assertEqual(evidence['bits_flipped'], 2)
            for name, data in content.items():
                trial = copy / NS / name
                self.assertFalse(os.path.samefile(trial, self.source / NS / name))
                if name == 'state.slots':
                    data = bytearray(data)
                    data[0] ^= 1
                    data[2*STRIDE] ^= 1
                self.assertEqual(trial.read_bytes(), data)
        self.assertFalse(copy.exists())
        self.assertEqual(content, {p.name:p.read_bytes() for p in (self.source / NS).iterdir()})

    def test_cut_write_keeps_valid_records_and_source(self):
        source=self.source / NS
        before=(source/'state.slots').read_bytes()
        with damage.damaged_copy(self.source,torn=True) as (copy,evidence):
            self.assertEqual(evidence['truncated_to_bytes'],69)
            self.assertEqual(evidence['bits_flipped'],0)
            self.assertEqual((copy/NS/'state.slots').read_bytes(),before[:69])
            for name in ('state.records','kv.records','kv.slots'):
                self.assertEqual((copy/NS/name).read_bytes(),(source/name).read_bytes())
        self.assertFalse(copy.exists())
        self.assertEqual((source/'state.slots').read_bytes(),before)
        self.assertEqual(damage.inspect(self.source)['state_slots'],2)

    def test_refuse_bad_records_preexisting_damage_and_low_space(self):
        for name, offset in [('state.records',28),('state.records',4100),('state.slots',5)]:
            path = self.source / NS / name
            clean = path.read_bytes()
            damaged = bytearray(clean)
            damaged[offset] ^= 64
            path.write_bytes(damaged)
            with self.assertRaises(ValueError):
                damage.inspect(self.source)
            path.write_bytes(clean)
        with patch.object(damage.shutil, 'disk_usage') as space:
            space.return_value.free = damage.RESERVE
            with self.assertRaises(ValueError), damage.damaged_copy(self.source):
                self.fail('unexpected copy')
        self.assertEqual(list(self.base.iterdir()), [self.source])

    def test_refuse_busy_or_non_synthetic(self):
        with (self.source / NS / 'lock').open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                damage.inspect(self.source)
        alias = self.base / 'stability-alias'
        alias.symlink_to(self.source)
        with self.assertRaises(ValueError):
            damage.inspect(alias)
        regular = self.source.rename(self.base/'prefix-cache')
        with self.assertRaises(ValueError):
            damage.inspect(regular)

    def test_refuse_hardlink(self):
        os.link(self.source / NS / 'state.slots', self.base / 'other')
        with self.assertRaises(ValueError):
            damage.inspect(self.source)

    def test_dispose_after_aborted_replay_and_keep_busy_copy(self):
        with self.assertRaisesRegex(RuntimeError,'replay failed'):
            with damage.damaged_copy(self.source) as (trial,_):
                raise RuntimeError('replay failed')
        self.assertFalse(trial.exists())
        with ExitStack() as stack:
            with self.assertRaisesRegex(RuntimeError,'Trial still in use'):
                with damage.damaged_copy(self.source) as (trial,_):
                    held = stack.enter_context((trial / NS / 'lock').open('rb'))
                    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertTrue(trial.exists())


if __name__ == '__main__':
    unittest.main()
