"""Host-only safetensors reader tests. No NumPy, MLX, model, or network access."""
from contextlib import closing
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from media_stream import StreamingWeights, readinto


class HostReader(StreamingWeights):
    """Exercise the real index and storage code, stopping at the MLX boundary."""

    @staticmethod
    def _array(spec, raw, shape=None):
        return (spec.dtype, spec.shape if shape is None else shape, bytes(raw))


def tensor(a, b, shape=None, dtype='U8'):
    return dict(dtype=dtype, shape=[b-a] if shape is None else shape, data_offsets=[a,b])


class StreamTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, header, data=b'ab', name='1.safetensors'):
        raw = (header if isinstance(header,str) else json.dumps(header)).encode()
        raw += b' ' * (-len(raw) % 8)
        path = self.root/name
        path.write_bytes(len(raw).to_bytes(8,'little')+raw+data)
        return path

    def four_blocks(self):
        self.write({k:tensor(2*i,2*i+2) for i,k in enumerate('abcd')}, b'aabbccdd')
        return HostReader(self.root, 12)  # Two bytes per slot.

    def assert_closed(self, store, fds):
        self.assertIsNone(store.reader)
        self.assertFalse(store.fds)
        self.assertFalse(store.index)
        for fd in fds:
            with self.assertRaises(OSError):
                os.fstat(fd)

    def test_missing_truncated_oversized_header_and_wrong_file_type(self):
        store = HostReader(self.root, 48)
        with self.assertRaises(ValueError), store:
            pass
        path = self.root/'weights.safetensors'
        for prefix in (b'', b'\x08', (2**62).to_bytes(8,'little')+b'{}',
                       (2).to_bytes(8,'little')+b'{}', (5).to_bytes(8,'little')+b'{}'):
            path.write_bytes(prefix)
            with self.subTest(prefix=prefix), self.assertRaises(ValueError), store:
                pass
        path.unlink()
        os.mkfifo(path)
        with self.assertRaises(ValueError), store:
            pass
        path.unlink()
        target = self.write({'ok':tensor(0,2)}, name='fixture.bin')
        path.symlink_to(target)
        with self.assertRaises(OSError), store:
            pass
        self.assert_closed(store, [])

    def test_reject_malformed_and_ambiguous_index(self):
        item = json.dumps(tensor(0,2))
        for header in (
            '{"x":'+item+',"x":'+item+'}',
            '{"x":{"dtype":"U8","shape":[2],"shape":[2],"data_offsets":[0,2]}}',
            {'':tensor(0,2)}, {'x':tensor(1,2)}, {'x':tensor(0,1)},
            {'x':tensor(0,2),'y':tensor(1,2)}, {'x':tensor(0,3)},
            {'x':tensor(0,2,[True,2])}, {'x':tensor(0,2,[0,1])},
            {'x':tensor(0,2,[-1,-2])}, {'x':tensor(0,2,[3])},
            {'x':tensor(0,2,dtype='X')}, {'x':tensor(0,2,dtype='U32')},
            {'x':tensor(False,2)}, {'x':tensor(0,2.0,[2])},
            # A legitimate scalar takes an empty list. Strings and maps cannot stand in for it.
            {'x':tensor(0,2,'','F16')}, {'x':tensor(0,2,{},'F16')},
            {'x':None}, {'x':{}}, {'x':{'data_offsets':[0]}},
            [], {'x':tensor(0,2,[2]), 'y':tensor('0',2,[2])}
        ):
            with self.subTest(header=header):
                self.write(header)
                store = HostReader(self.root, 48)
                with self.assertRaises(ValueError), store:
                    pass
                self.assert_closed(store, [])

    def test_duplicate_across_shards_releases_all_descriptors(self):
        for name in ('1.safetensors','2.safetensors'):
            self.write({'same':tensor(0,2)}, name=name)
        real_open, fds = os.open, []
        def tracking(*args):
            fd = real_open(*args)
            fds.append(fd)
            return fd
        store = HostReader(self.root, 48)
        with patch('media_stream.os.open', side_effect=tracking), self.assertRaises(ValueError), store:
            pass
        self.assertEqual(len(fds), 2)
        self.assert_closed(store, fds)

    def test_partial_reads_continue_at_exact_byte_and_eof_fails(self):
        real_read, offsets = os.preadv, []
        def partial(fd, buffers, start):
            offsets.append(start)
            return real_read(fd,[buffers[0][:2]],start)
        with tempfile.TemporaryFile() as f:
            f.write(b'xxabcde')
            f.flush()
            target = bytearray(5)
            with patch('media_stream.os.preadv', side_effect=partial):
                readinto(f.fileno(),target,2)
            self.assertEqual(offsets, [2,4,6])
            self.assertEqual(target,b'abcde')
            with self.assertRaises(EOFError):
                readinto(f.fileno(),target,3)

    def test_requested_keys_only_and_per_shard_coalescing(self):
        # Header and request order differ from physical order. Never fetch the intervening tensor.
        self.write({'__metadata__':{'format':'test'}, 'c':tensor(6,8), 'a':tensor(0,2),
                    'gap':tensor(4,6), 'b':tensor(2,4)}, b'aabbXXcc')
        self.write({'d':tensor(0,2)}, b'dd', '2.safetensors')
        with HostReader(self.root,48) as store:
            self.assertEqual(store.stats()['logical_bytes'],0)
            self.assertEqual(set(store.keys()),set('abcd')|{'gap'})
            with patch('media_stream.readinto', wraps=readinto) as reads:
                result = store.load(['d','a','c','b','a'])
            self.assertEqual({k:v[-1] for k,v in result.items()}, {k:(k*2).encode() for k in 'abcd'})
            self.assertCountEqual([bytes(c.args[1]) for c in reads.call_args_list],[b'aabb',b'cc',b'dd'])
            stats = store.stats()
            self.assertEqual((stats['logical_bytes'], stats['read_spans'], stats['max_group_bytes']), (8,3,8))
            fds = store.fds.copy()
        self.assert_closed(store, fds)

    def test_bounded_group_admission_before_read(self):
        with self.four_blocks() as store:
            self.assertEqual(store.stats()['staging_cap_per_slot'],2)
            self.assertEqual(list(store.blocks([])),[])
            with self.assertRaises(ValueError):
                store.load([])
            with self.assertRaises(KeyError):
                store.load(['missing'])
            with self.assertRaises(ValueError):
                next(store.blocks([['a','b']]))
            self.assertEqual(store.stats()['logical_bytes'],0)

    def test_rows_preserve_duplicates_and_order_with_one_read_each(self):
        self.write({'table':tensor(0,8,[4,2])}, b'aabbccdd')
        with HostReader(self.root,48) as store:
            with patch('media_stream.readinto', wraps=readinto) as reads:
                result = store.rows('table', iter([3,1,3,0]))
            self.assertEqual(result, ('U8',(4,2),b'ddbbddaa'))
            self.assertEqual([c.args[2]-store.index['table'].offset for c in reads.call_args_list],[6,2,0])
            self.assertEqual(store.stats()['logical_bytes'],6)
            self.assertEqual(store.stats()['read_spans'],3)

    def test_packed_lru_keeps_row_order_and_exact_byte_bound(self):
        from media_anionex import RowCache
        self.write({'a':tensor(0,8,[4,2]), 'b':tensor(8,12,[2,2])},b'aabbccdd1122')
        with HostReader(self.root,48) as store:
            cache=RowCache(4)
            self.assertEqual(store.rows('a',[3,1,3],cache=cache)[2],b'ddbbdd')
            self.assertEqual(store.rows('a',[3],cache=cache)[2],b'dd')
            self.assertEqual(store.rows('b',[1],cache=cache)[2],b'22')
            self.assertEqual(store.rows('a',[3,1],cache=cache)[2],b'ddbb')
            self.assertEqual(cache.stats()['row_hits'],2)
            self.assertEqual(cache.stats()['evictions'],2)
            self.assertEqual(cache.peak,4)
            self.assertEqual(store.stats()['logical_bytes'],8)

    def test_invalid_scalar_and_oversize_row_requests_are_bounded(self):
        self.write({'table':tensor(0,8,[4,2]),'scalar':tensor(8,10,[],'F16')}, b'aabbccddxx')
        with HostReader(self.root,24) as store:
            for idx in ([],[-1],[4],[True],[1.0],[2,2,2]):
                with self.subTest(idx=idx), self.assertRaises(ValueError):
                    store.rows('table',idx)
            def too_many():
                yield from (0,1,2)
                self.fail('Reader consumed beyond the first over-budget row')
            with self.assertRaises(ValueError):
                store.rows('table',too_many())
            with self.assertRaises(ValueError):
                store.rows('scalar',[0])
            self.assertEqual(store.stats()['logical_bytes'],0)
            self.assertEqual(store.load(['scalar'])['scalar'],('F16',(),b'xx'))

    def test_prefetch_only_next_block_in_caller_order(self):
        reads, plans, conversions = [], [], []
        started, proceed = threading.Event(), threading.Event()
        def groups():
            for name in 'cadb':
                plans.append(name)
                yield [name]
        with self.four_blocks() as store:
            raw, convert = store._raw, store._array
            def read(plan):
                name = plan[0][0]
                reads.append((name,threading.get_ident()))
                if name=='a':
                    started.set()
                    if not proceed.wait(5):
                        raise TimeoutError('prefetch test stalled')
                return raw(plan)
            def array(spec,buf):
                conversions.append(threading.get_ident())
                return convert(spec,buf)
            store._raw, store._array = read,array
            with closing(store.blocks(groups())) as blocks:
                try:
                    result = [next(blocks)]
                    self.assertTrue(started.wait(5))
                    self.assertEqual(plans, ['c','a'])
                    self.assertEqual(store.stats()['blocks'],1)
                finally:
                    proceed.set()
                result.extend(blocks)
            self.assertEqual([next(iter(d)) for d in result],list('cadb'))
            self.assertEqual([k for k,_ in reads],list('cadb'))
            self.assertEqual(len(set(thread for _,thread in reads)),1)
            self.assertNotEqual(reads[0][1],threading.get_ident())
            self.assertEqual(conversions,[threading.get_ident()]*4)
            stats=store.stats()
            self.assertEqual((stats['blocks'],stats['prefetched_blocks'],stats['logical_bytes']),(4,3,8))

    def test_cancel_during_prefetch_joins_reader_before_close(self):
        started, release, completed = threading.Event(),threading.Event(),threading.Event()
        store = self.four_blocks()
        with self.assertRaises(InterruptedError), store:
            fds = store.fds.copy()
            raw = store._raw
            def read(plan):
                if plan[0][0]=='b':
                    started.set()
                    if not release.wait(5):
                        raise TimeoutError('shutdown test stalled')
                    data = raw(plan)
                    completed.set()
                    return data
                return raw(plan)
            store._raw = read
            # Hold the active read until shutdown begins, avoiding timing assumptions.
            shutdown = store.reader.shutdown
            def on_shutdown(*args, **kwargs):
                release.set()
                return shutdown(*args, **kwargs)
            store.reader.shutdown = on_shutdown
            with closing(store.blocks([[k] for k in 'abcd'])) as blocks:
                self.assertIn('a',next(blocks))
                self.assertTrue(started.wait(5))
                raise InterruptedError('consumer cancelled')
        self.assertTrue(completed.is_set())
        self.assertEqual((store.stats()['blocks'],store.stats()['logical_bytes']),(1,4))
        self.assert_closed(store, fds)

    def test_truncated_prefetch_is_propagated_and_cleaned_up(self):
        store = self.four_blocks()
        with self.assertRaises(EOFError), store:
            fds = store.fds.copy()
            path = self.root/'1.safetensors'
            path.write_bytes(path.read_bytes()[:-1])
            with closing(store.blocks([['a'],['d']])) as blocks:
                self.assertEqual(next(blocks)['a'][-1],b'aa')
                next(blocks)
        self.assert_closed(store, fds)
