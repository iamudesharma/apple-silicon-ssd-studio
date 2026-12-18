"""Test persistent checkpoint recovery on isolated copies of synthetic data.

Use only with an idle, single-model .deps/research/stability-<name> cache.
The CLI only verifies. For a replay, stop the trial worker before leaving
the damaged_copy context. This module never starts a server or runs a model.
"""
import argparse
from contextlib import contextmanager, ExitStack
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import tempfile


BASE = Path(__file__).resolve().parents[1] / '.deps/research'
MARKER = '.q4m1-v1'
FILES = {'lock', 'kv.records', 'kv.slots', 'state.records', 'state.slots'}
WINDOW = {'kv-window.records', 'kv-window.slots'}
LIMIT = 2 * 1024**3
RESERVE = 16 * 1024**3
CHUNK = 1024**2
# Pinned peer runtime/model/SlotFile.cpp:348-467 and engine/DiskLabels.hpp.
# Only state slots are unsegmented, with a 24-byte StateLabel.
HEADER = struct.Struct('<8sIIQII')
HEAD = struct.Struct('<IIQ')
RECORD_BYTES = 64


def _entry(value):
    for _ in range(8):
        value = (value >> 1) ^ (0x82f63b78 if value & 1 else 0)
    return value


CRC = tuple(_entry(i) for i in range(256))


def crc32c(data, previous=0):
    """Reflected Castagnoli polynomial, identical to the runtime's ARM CRC32C."""
    state = previous ^ 0xffffffff
    for byte in data:
        state = CRC[(state ^ byte) & 255] ^ (state >> 8)
    return state ^ 0xffffffff


def _private(path):
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or
            stat.S_IMODE(info.st_mode) != 0o700):
        raise ValueError(f'Expected private 0700 directory at {path}')


def _read(path):
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or
            info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600):
        raise ValueError(f'Expected a private, unlinked regular file at {path}')
    stream = os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb')
    if not os.path.samestat(info, os.fstat(stream.fileno())):
        stream.close()
        raise ValueError('Cache changed during open')
    return stream


def _signature(stream):
    info = os.fstat(stream.fileno())
    return (info.st_dev, info.st_ino, info.st_nlink, info.st_ctime_ns, info.st_mtime_ns, info.st_size)


@contextmanager
def _idle(source):
    root = Path(source).absolute()
    if (root.parent != BASE or not re.fullmatch(r'stability-[a-zA-Z0-9_-]{1,80}', root.name)
            or root.resolve(strict=True) != root):
        raise ValueError('Use a dedicated .deps/research/stability-<name> synthetic cache')
    _private(root)
    entries = {p.name for p in root.iterdir()}
    namespaces = entries - {MARKER}
    if MARKER not in entries or len(namespaces) != 1:
        raise ValueError('Expected the private marker and one model namespace')
    namespace, = namespaces
    if not re.fullmatch('[0-9a-f]{32}', namespace):
        raise ValueError('Unexpected cache namespace')
    folder = root / namespace
    _private(folder)
    with ExitStack() as stack:
        marker = stack.enter_context(_read(root / MARKER))
        lock = stack.enter_context(_read(folder / 'lock'))
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        names = {p.name for p in folder.iterdir()}
        if names not in (FILES, FILES | WINDOW) or _signature(marker)[-1] or _signature(lock)[-1]:
            raise ValueError('Unexpected files, unclean shutdown or invalid marker')
        files = {name: stack.enter_context(_read(folder / name)) for name in names - {'lock'}}
        before = {name: _signature(f) for name, f in files.items()}
        size = sum(sig[-1] for sig in before.values())
        if size > LIMIT or before['state.records'][-1] > CHUNK:
            raise ValueError('Synthetic cache exceeds the bounded test size')
        yield namespace, files, size
        if before != {name: _signature(f) for name, f in files.items()}:
            raise ValueError('Source cache changed during the test')


def _records(namespace, files):
    records, slots = files['state.records'], files['state.slots']
    header = records.read(4096)
    if len(header) != 4096:
        raise ValueError('Short state header')
    magic, version, label, stride, tag, checksum = HEADER.unpack_from(header)
    if (magic != b'SPLASHSF' or version != 1 or label != 24 or not 0 < stride <= LIMIT or
            tag != 32 or header[32:64] != namespace.encode() or
            crc32c(header[:28] + bytes(4) + header[32:64]) != checksum):
        raise ValueError('Wrong state format, namespace or header CRC-32C')
    length = _signature(slots)[-1]
    active = []
    index = 0
    while record := records.read(RECORD_BYTES):
        if len(record) != RECORD_BYTES:
            raise ValueError('Truncated state record')
        if any(record):
            magic, expected, payload = HEAD.unpack_from(record)
            offset = index * stride
            if (magic != 0x53524543 or not 0 < payload <= stride or offset+payload > length
                    or crc32c(record[:40]) != int.from_bytes(record[40:44], 'little')):
                raise ValueError('Invalid state label, bounds or record CRC-32C')
            slots.seek(offset)
            left, actual = payload, 0
            while left:
                piece = slots.read(min(CHUNK, left))
                if not piece:
                    raise ValueError('Truncated state')
                actual = crc32c(piece, actual)
                left -= len(piece)
            if actual != expected:
                raise ValueError('Source state CRC-32C already fails')
            active.append((offset, payload))
        index += 1
    if not active:
        raise ValueError('No occupied state records. Use a longer prefix and a clean shutdown.')
    return active


def inspect(source):
    with _idle(source) as (namespace, files, size):
        active = _records(namespace, files)
        return dict(namespace=namespace, source_bytes=size, state_slots=len(active),
                    verified_state_bytes=sum(n for _, n in active))


@contextmanager
def damaged_copy(source, *, torn=False):
    """Yield (cache_dir, evidence). Mutate only freshly created slot copies.

    Every valid state gets a one-bit error or the data file ends one byte
    before the first complete payload. Keep KV, records and original files intact.
    """
    with _idle(source) as (namespace, files, size):
        if shutil.disk_usage(BASE).free < RESERVE + size + 4 * CHUNK:
            raise ValueError('Insufficient space to keep 16 GiB free after the copy')
        active = _records(namespace, files)
        root = Path(tempfile.mkdtemp(prefix='damage-trial-', dir=BASE))
        folder = root / namespace
        try:
            folder.mkdir(mode=0o700)
            (root / MARKER).touch(mode=0o600, exist_ok=False)
            (folder / 'lock').touch(mode=0o600, exist_ok=False)
            for name, original in files.items():
                original.seek(0)
                # O_EXCL binds the only writable handle to a brand-new inode.
                fd = os.open(folder / name, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, 'w+b') as dest:
                    shutil.copyfileobj(original, dest, CHUNK)
                    if dest.tell() != _signature(original)[-1]:
                        raise ValueError('File changed during copy')
                    if name == 'state.slots' and torn:
                        dest.truncate(sum(active[0])-1)
                    elif name == 'state.slots':
                        for offset, _ in active:
                            dest.seek(offset)
                            byte, = dest.read(1)
                            dest.seek(offset)
                            dest.write(bytes([byte ^ 1]))
                            dest.seek(offset)
                            if dest.read(1) != bytes([byte ^ 1]):
                                raise ValueError('Test copy did not record the changed bit')
                    dest.flush()
                    os.fsync(dest.fileno())
            yield root, dict(namespace=namespace, source_bytes=size, damaged_state_slots=len(active),
                             verified_state_bytes=sum(n for _, n in active), bits_flipped=0 if torn else len(active),
                             truncated_to_bytes=sum(active[0])-1 if torn else None)
        finally:
            # Do not tear a live trial cache out from under a reader. Leave
            # the private directory in place if the caller did not stop it.
            if (folder / 'lock').exists():
                with _read(folder / 'lock') as lock:
                    try:
                        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as error:
                        raise RuntimeError(f'Trial still in use, kept {root}') from error
                    shutil.rmtree(root)
            else:
                shutil.rmtree(root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', type=Path, required=True, metavar='SYNTHETIC_ROOT')
    print(json.dumps(inspect(parser.parse_args().check_only)))
