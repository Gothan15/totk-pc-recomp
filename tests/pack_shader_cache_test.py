"""tools/pack_shader_cache.py on a fake shader cache: the pack layout gfx_shader.c reads (sorted index, bounds, data),
loose files folded in and deleted, a second run merging new loose files, a loose file winning over its packed copy,
malformed files skipped, --keep, the garbage collection of unreferenced entries, and the parallel reads: same bytes as serial, the worker choice, the read-ahead caps
and the fallback to serial reads when the parallel path fails. No game files; stdlib only.

Run: python tests/pack_shader_cache_test.py
"""
import contextlib
import hashlib
import io
import shutil
import struct
import sys
import tempfile
import threading
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import pack_shader_cache as psc  # noqa: E402

USE = struct.pack('<5I', 0x4d554b54, 1, 3, 0, 1)   # gfx_shader.c use_store


def name(seed):
    return hashlib.sha256(seed.encode()).hexdigest()


class InlinePool:
    """Stands in for ThreadPoolExecutor: runs each read at submit, records the submits, and raises the error of a
    thread that does not start after fail_after of them."""

    def __init__(self, submitted, fail_after=None):
        self.submitted, self.fail_after = submitted, fail_after

    def submit(self, fn, *args):
        if self.fail_after is not None and len(self.submitted) >= self.fail_after:
            raise RuntimeError("can't start new thread")
        self.submitted.append(args)
        future = Future()
        future.set_result(fn(*args))
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        pass


def read_pack(path):
    """{(kind, name hex): bytes}, checking what gfx_shader.c pack_open checks."""
    b = path.read_bytes()
    assert b[:8] == psc.MAGIC
    count = struct.unpack_from('<I', b, 8)[0]
    out, last = {}, None
    for i in range(count):
        nm, kind, size, offset = struct.unpack_from('<32sIIQ', b, 16 + 48 * i)
        assert offset + size <= len(b) and offset >= 16 + 48 * count
        assert last is None or (last[0], last[1]) < (kind, nm), 'index not sorted by (kind, name)'
        last = (kind, nm)
        out[(kind, nm.hex())] = b[offset:offset + size]
    return out


class PackTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = Path(self.tmp.name) / 'shader-cache'
        (self.cache / 'in').mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def shader(self, seed, spv=b'\x03\x02\x23\x07spirv', res=b'{"x":1}'):
        k = name(seed)
        (self.cache / f'{k}.spv').write_bytes(spv + seed.encode())
        (self.cache / f'{k}.res.json').write_bytes(res)
        (self.cache / f'{name("use" + seed)}.use').write_bytes(USE)
        (self.cache / 'in').mkdir(exist_ok=True)   # in_store makes it again after a pack removed it
        (self.cache / 'in' / f'{name("in" + seed)}.in').write_bytes(b'TKSI' + seed.encode())
        return k

    def test_pack_holds_every_file_and_deletes_the_loose_ones(self):
        keys = [self.shader(str(i)) for i in range(50)]
        (self.cache / 'notes.txt').write_text('kept')
        (self.cache / f'{keys[0]}.code').write_bytes(b'kept too')
        n, new, skipped, _ = psc.pack(self.cache)
        self.assertEqual((n, new, skipped), (200, 200, 0))
        got = read_pack(self.cache / psc.PACK)
        self.assertEqual(got[(1, keys[3])], b'\x03\x02\x23\x07spirv3')
        self.assertEqual(got[(2, keys[3])], b'{"x":1}')
        self.assertEqual(got[(3, name('use3'))], USE)
        self.assertEqual(got[(4, name('in3'))], b'TKSI3')
        left = sorted(p.name for p in self.cache.iterdir())
        self.assertEqual(left, sorted([psc.PACK, 'notes.txt', f'{keys[0]}.code']))   # in/ removed when empty

    def test_second_run_merges_new_loose_files_and_loose_wins(self):
        a = self.shader('a')
        psc.pack(self.cache)
        b = self.shader('b')
        (self.cache / f'{a}.res.json').write_bytes(b'{"newer":1}')
        n, new, _, _ = psc.pack(self.cache)
        got = read_pack(self.cache / psc.PACK)
        self.assertEqual(n, 8)
        self.assertEqual(new, 5)
        self.assertEqual(got[(2, a)], b'{"newer":1}')
        self.assertEqual(got[(1, b)], b'\x03\x02\x23\x07spirvb')

    def test_malformed_files_are_skipped_or_replaced_by_the_packed_copy(self):
        a = self.shader('a')
        psc.pack(self.cache)
        (self.cache / f'{name("usea")}.use').write_bytes(b'short')   # bad loose copy: the packed one stays
        (self.cache / f'{name("bad")}.use').write_bytes(b'short')    # bad and nowhere else: skipped
        (self.cache / f'{name("empty")}.spv').write_bytes(b'')
        n, _, skipped, _ = psc.pack(self.cache)
        got = read_pack(self.cache / psc.PACK)
        self.assertEqual(got[(3, name('usea'))], USE)
        self.assertNotIn((3, name('bad')), got)
        self.assertEqual((n, skipped), (4, 2))
        self.assertTrue((self.cache / f'{name("bad")}.use').exists())   # never deleted unless packed

    def test_keep_leaves_the_loose_files(self):
        k = self.shader('a')
        psc.pack(self.cache, keep=True)
        self.assertTrue((self.cache / f'{k}.spv').exists())
        self.assertEqual(len(read_pack(self.cache / psc.PACK)), 4)

    def test_parallel_pack_is_byte_identical_for_fresh_and_incremental_inputs(self):
        for i in range(80):
            self.shader(str(i))
        serial = self.cache.parent / 'serial'
        shutil.copytree(self.cache, serial)
        self.assertEqual(psc.pack(self.cache, read_workers=8), psc.pack(serial, read_workers=1))
        self.assertEqual((self.cache / psc.PACK).read_bytes(), (serial / psc.PACK).read_bytes())
        self.shader('new')
        (self.cache / f'{name("0")}.res.json').write_bytes(b'{"changed":true}')
        (self.cache / f'{name("use1")}.use').write_bytes(b'invalid loose copy')
        shutil.copytree(self.cache, serial, dirs_exist_ok=True)
        self.assertEqual(psc.pack(self.cache, read_workers=8), psc.pack(serial, read_workers=1))
        self.assertEqual((self.cache / psc.PACK).read_bytes(), (serial / psc.PACK).read_bytes())

    def test_prefetch_preserves_order_and_bounds_inflight_reads(self):
        keys = [(1, bytes([i])) for i in range(100)]
        # The first yielded result must not require reading every file; only the bounded prefetch can start.
        with mock.patch.object(psc, 'read_loose', return_value=b'data') as read:
            iterator = psc.prefetched_files(keys, dict.fromkeys(keys, Path('fixture')), 3)
            self.assertEqual(next(iterator), (keys[0], b'data'))
            self.assertLessEqual(read.call_count, 6)
            self.assertEqual([key for key, _ in iterator], keys[1:])

    def test_read_workers_follow_the_cpus_and_free_memory(self):
        plenty = 8 << 30
        for cpus, want in ((None, 1), (1, 1), (2, 1), (3, 1), (4, 2), (6, 3), (8, 4), (12, 6), (16, 8), (64, 8)):
            with self.subTest(cpus=cpus):
                self.assertEqual(psc.read_workers(cpus, plenty), want)
                self.assertEqual(psc.read_workers(cpus, None), want)   # free memory unknown: by the CPUs alone
        self.assertEqual(psc.read_workers(24, psc.LOW_FREE_RAM - 1), 1)
        self.assertEqual(psc.read_workers(24, psc.LOW_FREE_RAM), 8)
        self.assertEqual(psc.read_workers(24, 0), 1)

    def test_pack_without_read_workers_uses_the_machine_choice(self):
        self.shader('a')
        with mock.patch.object(psc, 'machine_read_workers', return_value=(1, 'test')) as choice:
            self.assertEqual(psc.pack(self.cache)[0], 4)
        choice.assert_called_once()
        with mock.patch.object(psc.hostmem, 'available_ram', side_effect=OSError('no answer')):
            self.assertEqual(psc.machine_read_workers()[0], psc.read_workers(psc.os.cpu_count(), None))

    def test_read_ahead_stays_under_the_byte_cap_and_a_large_file_goes_alone(self):
        mib = 1 << 20
        keys = [(1, bytes([i])) for i in range(40)]
        sizes = {k: 10 * mib for k in keys}
        sizes[keys[20]] = 100 * mib   # larger than the cap on its own
        loose = dict.fromkeys(keys, Path('fixture'))
        submitted = []
        with mock.patch.object(psc, 'ThreadPoolExecutor', lambda max_workers: InlinePool(submitted)), \
                mock.patch.object(psc, 'read_loose', return_value=b'x'):
            got = []
            for key, _ in psc.prefetched_files(keys, loose, 8, sizes, max_bytes=32 * mib):
                ahead = keys[len(got):len(submitted)]   # read and not yet given out, this one included
                self.assertTrue(sum(sizes[k] for k in ahead) <= 32 * mib or ahead == [key], (key, len(ahead)))
                self.assertLessEqual(len(ahead), 16)
                got.append(key)
        self.assertEqual(got, keys)

    def test_a_failing_parallel_path_falls_back_to_serial_reads(self):
        for i in range(80):
            self.shader(str(i))
        reference = self.cache.parent / 'reference'
        shutil.copytree(self.cache, reference)
        psc.pack(reference, read_workers=1)
        main_thread = threading.main_thread()

        def no_thread_after_forty(max_workers):
            return InlinePool([], fail_after=40)

        def no_executor(max_workers):
            raise RuntimeError("can't start new thread")

        real_read = psc.read_loose
        calls = [0]

        def out_of_memory_in_a_reader(path):
            if threading.current_thread() is not main_thread:
                calls[0] += 1
                if calls[0] > 30:
                    raise MemoryError()
            return real_read(path)

        failures = {
            'thread start': mock.patch.object(psc, 'ThreadPoolExecutor', no_thread_after_forty),
            'executor': mock.patch.object(psc, 'ThreadPoolExecutor', no_executor),
            'reader MemoryError': mock.patch.object(psc, 'read_loose', out_of_memory_in_a_reader),
        }
        for what, failure in failures.items():
            with self.subTest(failure=what):
                cache = self.cache.parent / what.replace(' ', '-')
                shutil.copytree(self.cache, cache)
                out = io.StringIO()
                with failure, contextlib.redirect_stdout(out):
                    n, new, skipped, _ = psc.pack(cache, read_workers=8)
                self.assertIn('parallel reads failed', out.getvalue())
                self.assertEqual((n, new, skipped), (320, 320, 0))
                self.assertEqual((cache / psc.PACK).read_bytes(), (reference / psc.PACK).read_bytes())
                self.assertEqual(sorted(p.name for p in cache.iterdir()), [psc.PACK])

    def test_an_error_of_the_caller_is_not_taken_for_a_reader_failure(self):
        keys = [(1, bytes([i])) for i in range(10)]
        iterator = psc.prefetched_files(keys, {}, 4)
        next(iterator)
        with self.assertRaises(ValueError):
            iterator.throw(ValueError('disk full'))

    def test_a_broken_pack_is_rebuilt_from_the_loose_files(self):
        self.shader('a')
        (self.cache / psc.PACK).write_bytes(b'garbage')
        n, _, _, _ = psc.pack(self.cache)
        self.assertEqual(n, 4)

    def bounded_read_pack(self, path):
        """Record real file reads; fail before a corrupt count can request a large allocation, even before the fix."""
        requests = []
        with path.open('rb') as f:
            read = f.read

            def bounded(n):
                requests.append(n)
                self.assertLessEqual(n, 1024, 'corrupt index count reached the allocating read')
                return read(n)

            with mock.patch.object(psc, 'open', return_value=f, create=True), \
                    mock.patch.object(f, 'read', side_effect=bounded):
                result = psc.read_pack(path)
        return result, requests

    def test_truncated_index_is_rejected_before_reading_it(self):
        path = self.cache / psc.PACK
        for count in (1, 0xffffffff):
            with self.subTest(count=count):
                path.write_bytes(psc.MAGIC + struct.pack('<II', count, 0))
                result, requests = self.bounded_read_pack(path)
                self.assertEqual(result, {})
                self.assertEqual(requests, [16])

    def test_runtime_index_limit_is_checked_before_reading_it(self):
        path = self.cache / psc.PACK
        count = (1 << 24) + 1   # gfx_shader.c pack_open rejects more than 2**24 entries
        path.write_bytes(psc.MAGIC + struct.pack('<II', count, 0))
        with mock.patch.object(psc.os, 'fstat', return_value=SimpleNamespace(st_size=16 + 48 * count)):
            result, requests = self.bounded_read_pack(path)
        self.assertEqual(result, {})
        self.assertEqual(requests, [16])

    def test_short_read_after_the_size_check_is_still_rejected(self):
        path = self.cache / psc.PACK
        path.write_bytes(psc.MAGIC + struct.pack('<II', 1, 0) + bytes(24))
        with mock.patch.object(psc.os, 'fstat', return_value=SimpleNamespace(st_size=64)):
            result, requests = self.bounded_read_pack(path)
        self.assertEqual(result, {})
        self.assertEqual(requests, [16, 48])

    def test_a_truncated_pack_is_rebuilt_from_the_loose_files(self):
        key = self.shader('a')
        (self.cache / psc.PACK).write_bytes(psc.MAGIC + struct.pack('<II', 4096, 0))
        n, new, skipped, size = psc.pack(self.cache)
        self.assertEqual((n, new, skipped), (4, 4, 0))
        self.assertEqual(size, (self.cache / psc.PACK).stat().st_size)
        self.assertEqual(read_pack(self.cache / psc.PACK)[(1, key)], b'\x03\x02\x23\x07spirva')

    def test_a_valid_empty_pack_is_not_rewritten(self):
        path = self.cache / psc.PACK
        data = psc.MAGIC + struct.pack('<II', 0, 0)
        path.write_bytes(data)
        before = path.stat().st_mtime_ns
        self.assertEqual(psc.pack(self.cache), (0, 0, 0, len(data)))
        self.assertEqual(path.read_bytes(), data)
        self.assertEqual(path.stat().st_mtime_ns, before)


class GcTest(unittest.TestCase):
    """The garbage collection: entries no prepared/answers/pipeline-keys record references are dropped at pack
    time, referenced ones never are, and every doubt keeps the entry."""

    XLATE = bytes(range(32))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cache = self.root / 'shader-cache'
        (self.cache / 'in').mkdir(parents=True)
        (self.root / 'totk_xlate.id').write_text(self.XLATE.hex())

    def tearDown(self):
        self.tmp.cleanup()

    def variant(self, seed):
        """A variant's four files under the names gfx_shader.c gives them; returns (input id, code hash)."""
        iid = hashlib.sha256(f'iid{seed}'.encode()).digest()
        code = hashlib.sha256(f'code{seed}'.encode()).digest()
        key = psc.cache_key(self.XLATE, iid).hex()
        (self.cache / f'{key}.spv').write_bytes(b'spv' + seed.encode())
        (self.cache / f'{key}.res.json').write_bytes(b'{}')
        (self.cache / f"{psc.use_name(self.XLATE, code).hex()}.use").write_bytes(USE)
        (self.cache / 'in').mkdir(exist_ok=True)
        (self.cache / 'in' / f'{iid.hex()}.in').write_bytes(b'TKSI' + seed.encode())
        return iid, code

    def prepared(self, *iids):
        recs = b''.join(bytes([1, 0, 0, 0]) + iid for iid in iids)
        (self.root / 'shader-prepared.bin').write_bytes(b'TOTKSPRP' + struct.pack('<II', 1, psc.PRP_REC) + recs)

    def answers(self, *pairs):
        recs = b''.join(struct.pack('<I', 1) + code + iid + bytes(psc.ANS_REC - 68) for iid, code in pairs)
        (self.root / 'shader-answers.bin').write_bytes(b'TOTKSANS' + struct.pack('<II', 1, psc.ANS_REC) + recs)

    def programs(self, *codes):
        recs = b''.join(struct.pack('<III', 1, 0, 0) + code + bytes(0x880) for code in codes)
        (self.root / 'seed-programs.bin').write_bytes(b'TOTKSPRG' + struct.pack('<II', 1, 0) + recs)

    def keys(self, *iids):
        recs = b''.join(iid + bytes(32) + struct.pack('<II', 0, 7) + bytes(64) for iid in iids)
        (self.root / 'pipeline-keys.bin').write_bytes(b'TOTKPKEY' + struct.pack('<II', 4, 136) + recs)

    def test_unreferenced_generation_dropped_referenced_union_kept(self):
        a, b, c, dead = (self.variant(s) for s in 'abcd')
        self.prepared(a[0])
        self.answers(b)
        self.keys(c[0])
        self.programs(a[1], b[1], c[1])
        stats = {}
        n, new, skipped, size = psc.pack(self.cache, gc_backup=True, stats=stats)
        self.assertEqual((n, skipped), (12, 0))
        self.assertEqual(stats['dropped'], 4)
        got = read_pack(self.cache / psc.PACK)
        for iid, _ in (a, b, c):
            self.assertIn((4, iid.hex()), got)
            self.assertIn((1, psc.cache_key(self.XLATE, iid).hex()), got)
        self.assertNotIn((4, dead[0].hex()), got)
        bak = read_pack(self.cache / (psc.PACK + '.gc-bak'))
        self.assertEqual(len(bak), 4)
        self.assertIn((4, dead[0].hex()), bak)
        self.assertEqual(sorted(p.name for p in self.cache.iterdir()),
                         sorted([psc.PACK, psc.PACK + '.gc-bak']))   # loose dropped files deleted too

    def test_no_base_or_malformed_records_collect_nothing(self):
        self.variant('a')
        self.variant('b')
        stats = {}
        self.assertEqual(psc.pack(self.cache, stats=stats)[0], 8)   # no prepared/answers beside the cache
        self.assertEqual(stats['dropped'], 0)
        (self.root / 'shader-answers.bin').write_bytes(b'garbage')
        self.variant('c')
        stats = {}
        self.assertEqual(psc.pack(self.cache, stats=stats)[0], 12)
        self.assertEqual(stats['dropped'], 0)
        self.assertTrue(any('not fully readable' in note for note in stats['notes']))

    def test_unknown_translator_keys_keep_spv_but_collect_inputs(self):
        a, dead = self.variant('a'), self.variant('b')
        self.prepared(a[0])
        (self.root / 'totk_xlate.id').write_text(bytes([9] * 32).hex())   # host answers, or a new translator
        stats = {}
        psc.pack(self.cache, stats=stats)
        got = read_pack(self.cache / psc.PACK)
        self.assertIn((1, psc.cache_key(self.XLATE, dead[0]).hex()), got)   # not proven dead: kept
        self.assertNotIn((4, dead[0].hex()), got)                            # input ids do not depend on it
        self.assertTrue(any('kept' in note for note in stats['notes']))

    def test_cap_never_drops_a_referenced_entry_and_gc_can_be_turned_off(self):
        a, dead = self.variant('a'), self.variant('b')
        (self.cache / f"{psc.cache_key(self.XLATE, a[0]).hex()}.spv").write_bytes(b'x' * (2 << 20))
        self.prepared(a[0])
        stats = {}
        psc.pack(self.cache, max_mib=1, stats=stats)
        self.assertGreater(stats['over_cap'], 0)   # over the cap, and the referenced entry stayed anyway
        self.assertIn((1, psc.cache_key(self.XLATE, a[0]).hex()), read_pack(self.cache / psc.PACK))
        (self.root / 'totk.ini').write_text('[performance]\ncache_gc = 0\n')
        self.variant('b')
        stats = {}
        psc.pack(self.cache, stats=stats)
        self.assertEqual(stats['dropped'], 0)
        self.assertEqual(len(read_pack(self.cache / psc.PACK)), 8)

    def test_collection_rewrites_a_pack_with_no_loose_files(self):
        a, dead = self.variant('a'), self.variant('b')
        psc.pack(self.cache, gc=False)
        before = (self.cache / psc.PACK).stat().st_size
        self.prepared(a[0])
        self.programs(a[1])
        stats = {}
        n, new, _, size = psc.pack(self.cache, stats=stats)
        self.assertEqual((n, new, stats['dropped']), (4, 0, 4))
        self.assertLess(size, before)

if __name__ == '__main__':
    unittest.main()
