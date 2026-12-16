"""Fold the loose files of a shader cache into <cache>/shader-cache.pack and delete them.

The translator writes four files per shader into the cache (runtime/gfx_shader.c): <key>.spv, <key>.res.json,
<name>.use and in/<input id>.in, about 117,000 files after an install, which are slow to copy, back up, scan and sync.
totk.exe reads the pack first and the loose files after it, and keeps writing new translations as loose files, so
this tool can run again at any time the game is closed: it merges the existing pack with the loose files (a loose file
wins over a packed one of the same name) and writes the pack anew. The installer runs it after preparing the shaders.

Layout, little-endian (gfx_shader.c, section "cache pack"): b'TKSPACK1', u32 count, u32 0, then count entries of 48
bytes sorted by (kind, name): name (the 32 bytes the file name's 64 hex digits spell), u32 kind (1 .spv, 2 .res.json,
3 .use, 4 in/*.in), u32 size, u64 offset; then the data.

    python tools\\pack_shader_cache.py <install folder>\\shader-cache [--keep]

--keep leaves the loose files in place. Close the game first: a running totk.exe has read the old pack's index.

Garbage collection (cache_gc, default on): entries no record beside the cache references any more are dropped
instead of folded back in -- a dead generation (old game, translator, GPU answers or mod) otherwise stays in the
pack for ever. The referenced set is the union of shader-prepared.bin, shader-answers.bin (and the seed pair)
and pipeline-keys.bin in the install folder: their input ids keep the in/*.in entries, and with the translator
identity (totk_xlate.id, else the sha256 of totk_xlate.exe) the cache keys and use-mask names those ids and
code hashes imply keep the .spv/.res.json/.use entries (gfx_shader.c key_of_input/use_name). Anything that
cannot be proven unreferenced is kept: a missing or malformed record file, no prepared/answers file at all, an
unknown translator identity, or a computed key set that barely overlaps the cache (host answers mixed into the
identity, or a translator change whose prepare has not run yet) each turn the affected part of the collection
off and say so. Dropped entries are reconstructible: a referenced input stays, and an unreferenced one is
retranslated from shader-answers/programs if play ever asks for it again. The new pack is written to a
temporary file, fsynced, its index re-read and checked, and only then atomically replaces the old one, so a
crash or a bad write leaves the old pack whole; --gc-backup also writes the dropped entries to
shader-cache.pack.gc-bak (a pack of their own) before the replace. shader_cache_max_mib (default 2048, 0: no
cap) is a reporting cap, never a reason to drop a referenced entry: over it after collection, the tool says by
how much. --no-gc folds everything in, as before; --max-mib overrides the cap for one run.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import islice
import os
import re
import struct
import sys
import time
from pathlib import Path

import hostmem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository (or release) root
from installer.ini import ini_value  # noqa: E402  (the one totk.ini parser)

MAGIC = b'TKSPACK1'
PACK = 'shader-cache.pack'
KINDS = {'.spv': 1, '.res.json': 2, '.use': 3, '.in': 4}
NAME = re.compile(r'([0-9a-f]{64})(\.spv|\.res\.json|\.use|\.in)')
USE_SIZE = 20   # gfx_shader.c use_store: magic, version, three masks
MAX_ENTRIES = 1 << 24   # gfx_shader.c pack_open's index limit
MAX_READERS = 8
# File data read ahead of the writer. The cache's files are 20 B to ~0.5 MiB (a 1.4.3 install: 117k files, 1.5 GiB),
# so the count limit (two files per reader) binds first; this cap keeps a cache of unusually large files from holding
# 16 of them in memory at once.
READ_AHEAD_BYTES = 32 << 20
# Below this much free RAM the files are read one at a time, as before the readers existed. It is 16 times the
# read-ahead cap, so the parallel path never asks for more than a sixteenth of what is free; under it the machine is
# already paging, and extra concurrent reads only compete with the page-ins of the other programs.
LOW_FREE_RAM = 512 << 20
KEY_VERSION = 4   # gfx_shader.c: in every cache key
ANS_REC = 216     # gfx_shader.c ANS_REC: stage, code hash, input id, packed answers, pad
PRP_REC = 36      # gfx_shader.c PRP_REC: stage, priority, 2 zero bytes, input id
PRG_HEAD = 12 + 32 + 0x880   # gfx_shader.c PRG_HEAD: stage, length, c1 length, code hash, control section
DEFAULT_MAX_MIB = 2048   # shader_cache_max_mib
# A computed cache-key set that matches less than this share of the referenced input ids in the cache is not
# trusted to prove .spv/.res.json entries dead (see the header): the collection of those kinds is skipped.
GC_OVERLAP = 0.5


def loose_files(cache):
    """({(kind, name): path}, {(kind, name): size}) of the cache's loose files; *.in only in in/. The sizes come with
    the directory listing on Windows and bound the read-ahead in prefetched_files."""
    found, sizes = {}, {}
    for folder, kinds in ((cache, (1, 2, 3)), (cache / 'in', (4,))):
        if not folder.is_dir():
            continue
        with os.scandir(folder) as it:
            for e in it:
                m = NAME.fullmatch(e.name)
                if not m or not e.is_file():
                    continue
                kind = KINDS[m.group(2)]
                if kind in kinds:
                    key = (kind, bytes.fromhex(m.group(1)))
                    found[key] = Path(e.path)
                    sizes[key] = e.stat().st_size
    return found, sizes


def read_pack(path):
    """{(kind, name): (offset, size)} of an existing pack; {} when there is none or it fails a check."""
    try:
        f = open(path, 'rb')
    except FileNotFoundError:
        return {}
    with f:
        size = os.fstat(f.fileno()).st_size
        head = f.read(16)
        if len(head) != 16 or head[:8] != MAGIC:
            print(f'{path}: not a cache pack, rebuilt from the loose files only', flush=True)
            return {}
        count = struct.unpack_from('<I', head, 8)[0]
        index_size = 48 * count
        # Check the count before read() allocates its buffer: a damaged header can request hundreds of GiB.
        if count > MAX_ENTRIES or index_size > size - 16:
            print(f'{path}: invalid index size, rebuilt from the loose files only', flush=True)
            return {}
        raw = f.read(index_size)
        if len(raw) != index_size:
            print(f'{path}: truncated index, rebuilt from the loose files only', flush=True)
            return {}
        out = {}
        for i in range(count):
            name, kind, length, offset = struct.unpack_from('<32sIIQ', raw, 48 * i)
            if offset + length <= size:
                out[(kind, name)] = (offset, length)
        return out


def valid(kind, data):
    return len(data) == USE_SIZE if kind == 3 else len(data) > 0


def read_workers(cpus=None, free=None):
    """Readers for this machine: one per two logical CPUs (one per core on SMT CPUs), 1 to MAX_READERS, and 1 when
    less than LOW_FREE_RAM is free. A reader spends its time in the kernel and in the antivirus scan of each opened
    file, which runs on threads of its own, so half the logical CPUs keep the disk and the scanner busy and leave the
    rest to them and to the setup window; a 1- or 2-CPU machine reads one file at a time. cpus: os.cpu_count();
    free: hostmem.available_ram(), None when unknown."""
    if free is not None and free < LOW_FREE_RAM:
        return 1
    return min(MAX_READERS, max(1, (cpus or 1) // 2))


def machine_read_workers():
    """read_workers() for this machine and a line saying why, for the log."""
    cpus = os.cpu_count()
    try:
        free = hostmem.available_ram()
    except (OSError, AttributeError, ValueError):   # no answer from the OS: decide by the CPU count alone
        free = None
    n = read_workers(cpus, free)
    known = 'free memory unknown' if free is None else f'{free / 2**20:.0f} MiB free memory'
    return n, f'{n} reader{"s" if n > 1 else ""} ({cpus} CPUs, {known})'


def read_loose(path):
    if path is not None:
        try:
            return path.read_bytes()
        except OSError:
            pass
    return None


def parallel_reads(keys, loose, workers, sizes, max_bytes):
    """(key, data) in the order of keys, read on a pool of workers threads. At most 2 * workers files and max_bytes of
    their data (by the listed size) are read ahead of the caller; a file larger than max_bytes is read alone."""
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        pending, held = deque(), 0   # (key, future or None, bytes reserved), and the reserved bytes in total
        following = iter(keys)
        key = next(following, None)
        while True:
            while key is not None and len(pending) < 2 * workers:
                size = sizes.get(key, 0) if key in loose else 0
                if pending and held + size > max_bytes:
                    break
                pending.append((key, pool.submit(read_loose, loose[key]) if key in loose else None, size))
                held += size
                key = next(following, None)
            if not pending:
                return
            done, future, size = pending.popleft()
            data = future.result() if future else None
            held -= size
            yield done, data
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def prefetched_files(keys, loose, workers, sizes=None, max_bytes=READ_AHEAD_BYTES):
    """(key, loose file's bytes or None) for every key in order, the same bytes as a serial read so the pack comes out
    identical. workers > 1 reads ahead on threads (parallel_reads). Any failure of that path (a thread that does not
    start, a MemoryError in a reader, an executor error) switches to serial reads from the first key not yet given
    out, so the pack still completes; a file that cannot be read gives None in either path."""
    given = 0
    if workers > 1:
        reads = parallel_reads(keys, loose, workers, sizes or {}, max_bytes)
        while True:
            try:
                item = next(reads)
            except StopIteration:
                return
            except Exception as e:   # noqa: BLE001  the serial path below reads the rest
                print(f'pack-cache: parallel reads failed ({type(e).__name__}: {e}); reading the remaining '
                      f'{len(keys) - given} files one at a time', flush=True)
                try:
                    reads.close()
                except Exception:   # noqa: BLE001  the pool is dropped either way
                    pass
                break
            yield item   # outside the try: errors of the caller never reach the fallback
            given += 1
    for key in islice(keys, given, None):
        yield key, read_loose(loose.get(key))


def _records(path, magic, versions, rec_size=None):
    """(records, problem): the whole records of a headered record file beside the cache (gfx_shader.c
    RecHeader, vk_pipeline.c KeysHeader: magic, version, record size), or ([], None) when there is no file.
    A file that exists but does not parse is a problem: its references are unknown, so nothing it might
    reference may be collected."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return [], None
    except OSError as e:
        return [], f'{path.name}: unreadable ({e})'
    if len(data) < 16 or data[:8] != magic:
        return [], f'{path.name}: not a {magic.decode()} file'
    version, size = struct.unpack_from('<II', data, 8)
    if version not in versions or size <= 0 or (rec_size is not None and size != rec_size):
        return [], f'{path.name}: version {version}, record size {size}; not understood'
    body = data[16:]
    return [body[i:i + size] for i in range(0, len(body) - size + 1, size)], None


def _program_hashes(path):
    """(code hashes, problem) of a shader-programs/seed-programs file: variable records, walked as
    gfx_shader.c prg_walk does; a torn tail is a problem only when whole records precede it in a file whose
    header parsed (the runtime cuts it off at open, so references after it are not live either way)."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return set(), None
    except OSError as e:
        return set(), f'{path.name}: unreadable ({e})'
    if len(data) < 16 or data[:8] != b'TOTKSPRG':
        return set(), f'{path.name}: not a TOTKSPRG file'
    version, size = struct.unpack_from('<II', data, 8)
    if version != 1 or size != 0:
        return set(), f'{path.name}: version {version}, record size {size}; not understood'
    out, o, body = set(), 0, data[16:]
    while len(body) - o >= PRG_HEAD:
        length, c1 = struct.unpack_from('<II', body, o + 4)
        total = PRG_HEAD + length + c1
        if length > 64 << 20 or c1 > length or total > len(body) - o:
            break
        out.add(body[o + 12:o + 44])
        o += total
    return out, None


def referenced(cache):
    """(input ids, code hashes, problems, have_base) referenced beside the cache: shader-prepared.bin,
    shader-answers.bin and seed-answers.bin (input ids and code hashes), pipeline-keys.bin (the input ids of
    its records, any version: vs, fs and has_fs lead every record), and the programs files (code hashes).
    have_base: a prepared or answers file was there and parsed -- without one the union is known to be
    incomplete (the seed the pack was built from is not named anywhere), so nothing is collected. The code
    hashes are complete only with a programs file beside the cache (prepared and pipeline-keys records name
    input ids, not programs), which the fifth value reports: without one, .use entries are all kept."""
    root = Path(cache).parent
    iids, hashes, problems, have_base, have_programs = set(), set(), [], False, False
    zero = bytes(32)
    recs, problem = _records(root / 'shader-prepared.bin', b'TOTKSPRP', (1,), PRP_REC)
    if problem:
        problems.append(problem)
    elif recs or (root / 'shader-prepared.bin').is_file():
        have_base = True
        iids |= {r[4:36] for r in recs if r[4:36] != zero}
    for name in ('shader-answers.bin', 'seed-answers.bin'):
        recs, problem = _records(root / name, b'TOTKSANS', (1,), ANS_REC)
        if problem:
            problems.append(problem)
        elif recs or (root / name).is_file():
            have_base = True
            iids |= {r[36:68] for r in recs if r[36:68] != zero}   # a seed record's id is zero until prepared
            hashes |= {r[4:36] for r in recs}
    recs, problem = _records(root / 'pipeline-keys.bin', b'TOTKPKEY', (3, 4))
    if problem:
        problems.append(problem)
    else:
        for r in recs:
            if len(r) >= 72:
                iids.add(r[:32])
                if struct.unpack_from('<I', r, 64)[0]:
                    iids.add(r[32:64])
    for name in ('shader-programs.bin', 'seed-programs.bin'):
        found, problem = _program_hashes(root / name)
        hashes |= found
        if problem:
            problems.append(problem)
        elif found or (root / name).is_file():
            have_programs = True
    return iids, hashes, problems, have_base, have_programs


def translator_id(cache):
    """The translator identity gfx_shader.c keys the cache by, as far as it can be known here: totk_xlate.id
    beside the cache (64 hex digits), else the sha256 of totk_xlate.exe. None when neither is there. Host
    answers other than the defaults are mixed into the identity at run time and are not knowable here; the
    overlap check in gc_drop is what keeps that case from dropping live entries."""
    root = Path(cache).parent
    try:
        text = (root / 'totk_xlate.id').read_text(encoding='ascii', errors='strict').strip()
        if re.fullmatch(r'[0-9a-fA-F]{64}', text):
            return bytes.fromhex(text)
    except (OSError, UnicodeDecodeError):
        pass
    for name in ('totk_xlate.exe', 'totk_xlate'):
        try:
            return hashlib.sha256((root / name).read_bytes()).digest()
        except OSError:
            continue
    return None


def cache_key(xlate, iid):
    """gfx_shader.c key_of_input: sha256("TKSK", KEY_VERSION, translator identity, input id)."""
    return hashlib.sha256(b'TKSK' + struct.pack('<I', KEY_VERSION) + xlate + iid).digest()


def use_name(xlate, code_hash):
    """gfx_shader.c use_name: sha256("TKSU", translator identity, code hash)."""
    return hashlib.sha256(b'TKSU' + xlate + code_hash).digest()


def gc_drop(cache, entries):
    """(dropped keys, notes) for entries {(kind, name): size}: the entries proven unreferenced (see the
    header). Referenced entries are never in the result; every doubt keeps the entry and adds a note."""
    iids, hashes, problems, have_base, have_programs = referenced(cache)
    if problems:
        return set(), [f'gc: off, references not fully readable: {"; ".join(problems)}']
    if not have_base:
        return set(), ['gc: off, no shader-prepared.bin or shader-answers.bin beside the cache to reference against']
    if not iids:
        return set(), ['gc: off, the record files reference no shader variant']
    notes = [f'gc: {len(iids)} referenced variants, {len(hashes)} referenced programs']
    keep = {(4, iid) for iid in iids} | {(1, iid) for iid in iids} | {(2, iid) for iid in iids}
    xlate = translator_id(cache)
    if xlate is None:
        notes.append('gc: translator identity unknown (no totk_xlate.id or totk_xlate.exe beside the cache); '
                     'only stored inputs are collected')
    else:
        keys = {cache_key(xlate, iid) for iid in iids}
        present = sum(1 for k in keys if (1, k) in entries or (2, k) in entries)
        if present >= GC_OVERLAP * len(keys):
            keep |= {(1, k) for k in keys} | {(2, k) for k in keys}
        else:
            notes.append(f'gc: only {present} of {len(keys)} referenced variants are in the cache under this '
                         'translator; .spv/.res.json entries are kept (host answers, or prepare has not run '
                         'since the translator changed)')
            keep |= {(1, name) for kind, name in entries if kind == 1}
            keep |= {(2, name) for kind, name in entries if kind == 2}
        if hashes and have_programs:
            uses = {use_name(xlate, h) for h in hashes}
            present_use = sum(1 for u in uses if (3, u) in entries)
            if present_use >= GC_OVERLAP * len(uses):
                keep |= {(3, u) for u in uses}
            else:
                notes.append(f'gc: only {present_use} of {len(uses)} referenced use masks are in the cache; '
                             '.use entries are kept')
                keep |= {(3, name) for kind, name in entries if kind == 3}
        else:
            keep |= {(3, name) for kind, name in entries if kind == 3}
    if xlate is None:
        keep |= {(kind, name) for kind, name in entries if kind != 4}
    return {key for key in entries if key not in keep}, notes


def ini_setting(cache, name, default):
    """cache_gc / shader_cache_max_mib for the install folder: TOTK_<NAME> in the environment wins, then
    totk.ini beside the cache (installer/ini.py ini_value, as runtime/cfg.c reads it), then the default.
    An unreadable or unparseable value is the default, never a guess at dropping more."""
    raw = os.environ.get('TOTK_' + name.upper())
    if raw is None:
        try:
            text = (Path(cache).parent / 'totk.ini').read_text(encoding='utf-8-sig', errors='replace')
        except OSError:
            text = ''
        raw = ini_value(text, name)
    if raw is None or raw == '':
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def pack(cache, keep=False, read_workers=None, progress=None, gc=None, max_mib=None, gc_backup=False, stats=None):
    """Fold the loose files into the pack, dropping the entries the garbage collection proves unreferenced
    (gc_drop; gc None reads cache_gc beside the cache, default on; max_mib None reads shader_cache_max_mib,
    default DEFAULT_MAX_MIB, 0 no cap -- a reporting cap only, referenced entries are kept over it).
    read_workers: concurrent file reads, 1..16; None picks them for the machine (machine_read_workers).
    stats, when given, is filled with the collection's figures: notes, dropped count and bytes, the pack's
    size before and after, and by how much the result is over the cap. Returns (entries, loose folded in,
    skipped, pack size), as before."""
    if read_workers is None:
        read_workers = machine_read_workers()[0]
    if not 1 <= read_workers <= 16:
        raise ValueError('read_workers must be 1..16')
    cache = Path(cache)
    out = cache / PACK
    packed = read_pack(out)
    loose, sizes = loose_files(cache)
    if gc is None:
        gc = ini_setting(cache, 'cache_gc', 1) != 0
    if max_mib is None:
        max_mib = ini_setting(cache, 'shader_cache_max_mib', DEFAULT_MAX_MIB)
    entries = {key: packed[key][1] for key in packed}
    entries.update(sizes)   # a loose file wins over its packed copy, its size included
    dropped, notes = gc_drop(cache, entries) if gc else (set(), ['gc: off (cache_gc = 0 or --no-gc)'])
    before = out.stat().st_size if out.is_file() else 0
    if stats is not None:
        stats.update(notes=notes, dropped=len(dropped),
                     dropped_bytes=sum(entries[key] for key in dropped), before=before, after=before,
                     over_cap=0, max_mib=max_mib)
    if not loose and not dropped:
        # Nothing to fold in and nothing to collect: every file of the cache is already in the pack, so writing
        # it again copies the same bytes over the same entries (1.37 GiB here, 2.6 s, and a file system that then
        # has the old pack's blocks to release as well). The installer runs this after every prepare.
        if stats is not None and max_mib:
            stats['over_cap'] = max(0, before - max_mib * 2**20)
        return len(packed), 0, 0, before
    keys = sorted((set(packed) | set(loose)) - dropped)
    tmp = out.with_name(PACK + '.tmp')
    bak_tmp = out.with_name(PACK + '.gc-bak.tmp')
    index, written, skipped, offset = [], [], 0, 16 + 48 * len(keys)
    old = open(out, 'rb') if packed else None
    bak = None
    try:
        if gc_backup and dropped:
            bak = open(bak_tmp, 'wb')
            bak.write(bytes(16 + 48 * len(dropped)))
        bak_index, bak_offset = [], 16 + 48 * len(dropped)
        with open(tmp, 'wb') as f:
            f.write(bytes(offset))   # header and index, written once the offsets are known
            for done, (key, data) in enumerate(prefetched_files(keys, loose, read_workers, sizes), 1):
                if progress and (done == len(keys) or done % 128 == 0):
                    progress('read', done, len(keys))
                if key in loose:   # a valid loose file, else the packed copy, else nothing
                    if data is not None and valid(key[0], data):
                        written.append(loose[key])
                    else:
                        data = None
                if data is None and key in packed:
                    old.seek(packed[key][0])
                    data = old.read(packed[key][1])
                if data is None or not valid(key[0], data):
                    skipped += 1
                    continue
                f.write(data)
                index.append(struct.pack('<32sIIQ', key[1], key[0], len(data), offset))
                offset += len(data)
            f.seek(0)
            f.write(MAGIC + struct.pack('<II', len(index), 0) + b''.join(index))
            f.flush()
            os.fsync(f.fileno())
        if bak is not None:
            for key in sorted(dropped):
                data = read_loose(loose.get(key))
                if (data is None or not valid(key[0], data)) and key in packed:
                    old.seek(packed[key][0])
                    data = old.read(packed[key][1])
                if data is None or not valid(key[0], data):
                    continue
                bak.write(data)
                bak_index.append(struct.pack('<32sIIQ', key[1], key[0], len(data), bak_offset))
                bak_offset += len(data)
            bak.seek(0)
            bak.write(MAGIC + struct.pack('<II', len(bak_index), 0) + b''.join(bak_index))
            bak.flush()
            os.fsync(bak.fileno())
            bak.close()
            bak = None
    finally:
        if old:
            old.close()
        if bak is not None:
            bak.close()
    # Verify before the replace: the temporary pack's index re-reads whole and names every entry written, so a
    # short or torn write never takes the old pack's place. On any doubt the old pack stays and the run fails.
    check = read_pack(tmp)
    if len(check) != len(index) or tmp.stat().st_size != offset:
        tmp.unlink(missing_ok=True)
        bak_tmp.unlink(missing_ok=True)
        raise RuntimeError(f'{tmp}: verification failed ({len(check)} of {len(index)} entries); '
                           f'{out} left as it was')
    if gc_backup and dropped:
        os.replace(bak_tmp, out.with_name(PACK + '.gc-bak'))
    os.replace(tmp, out)
    if stats is not None:
        stats['after'] = offset
        if max_mib:
            stats['over_cap'] = max(0, offset - max_mib * 2**20)
    if not keep:
        # The folded loose files and the collected ones go only now, with the new pack in place.
        gone = written + [loose[key] for key in sorted(dropped) if key in loose]
        for done, p in enumerate(gone, 1):
            p.unlink(missing_ok=True)
            if progress and (done == len(gone) or done % 128 == 0):
                progress('cleanup', done, len(gone))
        try:
            (cache / 'in').rmdir()   # only when empty
        except OSError:
            pass
    return len(index), len(written), skipped, offset


def main():
    ap = argparse.ArgumentParser(description='Fold a shader cache into shader-cache.pack.')
    ap.add_argument('cache', type=Path, help='the shader-cache folder next to totk.exe')
    ap.add_argument('--keep', action='store_true', help='keep the loose files')
    ap.add_argument('--no-gc', action='store_true',
                    help='fold every entry in, dropping none (default: collect the entries no prepared, '
                         'answers or pipeline-keys record beside the cache references; cache_gc = 0 in '
                         'totk.ini does the same)')
    ap.add_argument('--max-mib', type=int, metavar='MIB',
                    help=f'reporting cap for the pack (default: shader_cache_max_mib in totk.ini, else '
                         f'{DEFAULT_MAX_MIB}; 0: no cap). Referenced entries are kept over the cap')
    ap.add_argument('--gc-backup', action='store_true',
                    help='write the collected entries to shader-cache.pack.gc-bak before replacing the pack')
    ap.add_argument('--read-workers', type=int, choices=range(1, 17), metavar='1..16',
                    help='concurrent file reads (default: half the logical CPUs, 1 to 8, and 1 with less than '
                         f'{LOW_FREE_RAM >> 20} MiB free memory; 1 reads serially)')
    a = ap.parse_args()
    if not a.cache.is_dir():
        sys.exit(f'{a.cache} is not a folder')
    if a.read_workers:
        workers = a.read_workers
        print(f'pack-cache: {workers} reader{"s" if workers > 1 else ""} (--read-workers)', flush=True)
    else:
        workers, why = machine_read_workers()
        print(f'pack-cache: {why}', flush=True)
    last_progress = [0.0]
    def progress(phase, done, total):
        now = time.monotonic()
        if done == total or now - last_progress[0] >= 5:
            print(f'pack-cache: {phase}: {done} of {total} files', flush=True)
            last_progress[0] = now
    stats = {}
    n, new, skipped, size = pack(a.cache, a.keep, workers, progress, gc=False if a.no_gc else None,
                                 max_mib=a.max_mib, gc_backup=a.gc_backup, stats=stats)
    for note in stats.get('notes', []):
        print(f'pack-cache: {note}', flush=True)
    if stats.get('dropped'):
        print(f"pack-cache: gc: dropped {stats['dropped']} unreferenced entries, "
              f"{stats['dropped_bytes'] / 2**20:.1f} MiB of entry data; pack "
              f"{stats['before'] / 2**20:.0f} -> {stats['after'] / 2**20:.0f} MiB"
              f"{' (dropped entries in ' + PACK + '.gc-bak)' if a.gc_backup else ''}", flush=True)
    if stats.get('over_cap'):
        print(f"pack-cache: the pack is {stats['over_cap'] / 2**20:.0f} MiB over the "
              f"{stats['max_mib']} MiB cap with only referenced entries left; nothing referenced was dropped",
              flush=True)
    print(f'{a.cache / PACK}: {n} files, {size / 2**20:.0f} MiB ({new} loose files folded in'
          f'{", " + str(skipped) + " unreadable or empty skipped" if skipped else ""})', flush=True)


if __name__ == '__main__':
    main()
