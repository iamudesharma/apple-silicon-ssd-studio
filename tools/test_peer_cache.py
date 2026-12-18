"""Run the pinned qwen4m1 host cache tests in a disposable directory on macOS."""
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import tempfile
import time

if __package__:
    from .budgets import available_mib
    from .prepare_inkling_trial import BIN, CLT, SDK, SOURCE, UPSTREAM
else:
    from budgets import available_mib
    from prepare_inkling_trial import BIN, CLT, SDK, SOURCE, UPSTREAM


# dev/native.mk CPU recipes, including their production translation units.
FLAGS = '-std=c++20 -O2 -Wall -Wextra -Werror -Iruntime -Idev -mmacosx-version-min=26.4'.split()
KV = ('engine/KvPool', 'engine/KvCache')
CACHE = KV + ('engine/StateCache', 'engine/Cache', 'engine/WriteBehind',
              'engine/MemoryLedger', 'model/SlotFile')
SUITES = {
    'kv_page_cache_test': KV,
    'slot_file_test': ('model/SlotFile', 'model/SsdReaders'),
    'persistent_cache_test': CACHE,
    'engine_cache_test': CACHE,
}


def export(work, env):
    # No working-tree files or upstream build scripts. Disable replacement
    # refs and lazy fetching so a missing local commit fails offline.
    git = ['/usr/bin/git', '--no-optional-locks', '--no-replace-objects', '-C', str(SOURCE)]
    # Upstream marks dev/tests export-ignore, so read the committed blobs.
    listing = subprocess.check_output([*git, 'ls-tree', '-rz', UPSTREAM, 'runtime', 'dev/tests/engine'],
                                      cwd=work, env=env, timeout=30)
    entries = []
    for row in listing.rstrip(b'\0').split(b'\0'):
        mode, kind, digest, name = row.split(maxsplit=3)
        path = Path(name.decode())
        if mode != b'100644' or kind != b'blob' or path.is_absolute() or '..' in path.parts:
            raise ValueError(f'Unexpected tree entry {path}')
        if path.suffix in ('.cpp', '.h', '.hpp'):
            entries.append((digest, path))
    with tempfile.TemporaryFile(dir=work) as raw:
        subprocess.run([*git, 'cat-file', '--batch'], cwd=work, env=env, check=True, stdout=raw,
                       input=b''.join(digest+b'\n' for digest, _ in entries), timeout=30)
        raw.seek(0)
        for digest, path in entries:
            actual, kind, size = raw.readline().split()
            if actual != digest or kind != b'blob':
                raise ValueError(f'Unexpected Git object for {path}')
            data = raw.read(int(size))
            if raw.read(1) != b'\n':
                raise ValueError(f'Truncated Git object for {path}')
            (work / path).parent.mkdir(parents=True, exist_ok=True)
            (work / path).write_bytes(data)


def main():
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        raise SystemExit('These host tests require native Apple silicon macOS')
    print('qwen4m1 CPU cache suites from', UPSTREAM)
    print('No model, network, GPU or installed cache. Serial compilation.')
    with tempfile.TemporaryDirectory(prefix='q4-peer-cache-') as tmp:
        work = Path(tmp)
        if shutil.disk_usage(work).free < 1024**3:
            raise SystemExit('Insufficient space for temporary test build')
        env = dict(PATH=f'{BIN}:/usr/bin:/bin', DEVELOPER_DIR=str(CLT), LC_ALL='C',
                   HOME=tmp, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=str(work / 'modules'),
                   GIT_NO_LAZY_FETCH='1', GIT_ALLOW_PROTOCOL='', GIT_CONFIG_NOSYSTEM='1')
        export(work, env)
        compiler = [BIN / 'clang++', '-isysroot', SDK]

        def run(args, timeout=180):
            if (available_mib() or 0) < 1536:
                raise SystemExit('Low host headroom, stopping before the next command')
            subprocess.run(args, cwd=work, env=env, stdin=subprocess.DEVNULL,
                           check=True, timeout=timeout)

        run([compiler[0], '--version'])
        print('SDK', SDK, 'flags', *FLAGS)
        objects = {}
        for suite, units in SUITES.items():
            inputs = [f'runtime/{unit}.cpp' for unit in units] + [f'dev/tests/engine/{suite}.cpp']
            for src in inputs:
                if src not in objects:
                    dest = f'unit-{len(objects)}.o'
                    print('Compiling', src, flush=True)
                    run([*compiler, *FLAGS, '-c', src, '-o', dest])
                    objects[src] = dest
            run([*compiler, *FLAGS, *(objects[src] for src in inputs), '-o', suite])
            print('Running', suite, flush=True)
            start = time.monotonic()
            run([work / suite])
            print(f'PASS {suite} ({time.monotonic()-start:.3f} s)')
    print(f'Passed {len(SUITES)} suites. Removed build and fixtures.')
    print('Maximum child RSS including compiler (bytes)', resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


if __name__ == '__main__':
    main()
