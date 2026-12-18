"""Optional Inkling host-only build. No downloads, installation, launches or weight access.

Requires the qwen4m1 v2.0.0 checkout and the pinned v2.0.0 engine archive.
The caller must still verify the release frontend and model via prepare_peer.
Pass SPLASH_M1_RELEASE pointing at that verified frontend when using the trial.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile

if __package__:
    from . import prepare_peer as peer
else:
    import prepare_peer as peer


SOURCE = peer.BASE / 'qwen4m1'
TRIAL = peer.BASE / 'inkling-trial-1chunk'
CLT = Path('/Library/Developer/CommandLineTools')
BIN = CLT / 'usr/bin'
SDK = CLT / 'SDKs/MacOSX27.0.sdk'
UPSTREAM = 'c21e1663c9a51c0ae3fc770c61645f47c4341eeb'
RELEASE_ID = 'e9639ff574da75e788bc15064ad6ecad451fac43154b11c91c57730e5b5bb702'
MAKE_SHA = '19785a526ee55561720f48f7999326498899715e14447f4e8c433a3708b0f7db'
CXX = '-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4'
OBJCXX = CXX + ' -fobjc-arc'
LINK = '-framework Foundation -framework Metal -framework IOKit -framework IOSurface'
FLAGS = dict(runtime='qwen-hybrid-dflash8', engine_cxxflags=CXX,
             engine_objcxxflags=OBJCXX, engine_linkflags=LINK,
             production_metalflags=CXX.replace('c++20', 'metal4.0'))
MAIN = 'runtime/main.mm'
HEADER = 'build/engine/BuildIdentity.hpp'
ENGINE = 'build/splash'
ASSETS = {'LICENSE', 'THIRD_PARTY_NOTICES', 'UPSTREAM.md', 'qwen4m1', 'm1/start.py',
          'm1/ud.py', 'build/splash.metallib', 'build/host-step.metallib'}


def identity(files):
    """Replay dev/tools/build_identity.py as data. Never execute checkout scripts."""
    h = hashlib.sha256(b'splash-production-build-identity-v1\0')
    for kind, entries in ((b'constant', FLAGS), (b'file', files)):
        for name, value in sorted(entries.items()):
            h.update(kind + b'\0')
            for part in (name.encode(), value.encode() if isinstance(value, str) else value):
                h.update(len(part).to_bytes(8, 'big'))
                h.update(part)
    return h.hexdigest()


def header(digest):
    return (f'#pragma once\n#define SPLASH_BUILD_ID "src-{digest}"\n'
            f'#define SPLASH_BUILD_SOURCE_SHA256 "{digest}"\n').encode()


def check_binary(data, digest):
    # Thin Mach-O 64-bit ARM64. Require a single, matching source identity.
    if (data[:8] != bytes.fromhex('cffaedfe0c000001') or
            set(re.findall(rb'src-[0-9a-f]{64}', data)) != {b'src-' + digest.encode()}):
        raise ValueError('Engine architecture or build identity mismatch')


def patched_sources():
    for folder in (peer.ROOT / '.deps', peer.BASE, peer.PREBUILT, SOURCE, SOURCE / 'runtime',
                   SOURCE / 'dev', SOURCE / 'dev/tools'):
        peer.directory(folder)
    files = {}
    remaining = 8 * 1024**2
    for path in [SOURCE / 'Makefile', SOURCE / 'dev/tools/build_identity.py',
                 *(SOURCE / 'runtime').rglob('*')]:
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        remaining -= info.st_size
        if not stat.S_ISREG(info.st_mode) or remaining < 0:
            raise ValueError(f'Unexpected source file {path}')
        files[path.relative_to(SOURCE).as_posix()] = path.read_bytes()
    make = files.pop('Makefile')
    if hashlib.sha256(make).hexdigest() != MAKE_SHA or identity(files) != RELEASE_ID:
        raise ValueError(f'Expected pristine qwen4m1 runtime and Makefile at {UPSTREAM}')
    listing = make[make.index(b'ENGINE_CPP_SOURCES :='):make.index(b'ENGINE_OBJECTS :=')]
    units = re.findall(r'runtime/[\w/]+\.(?:cpp|mm)', listing.decode())
    units += ['runtime/metal/MetalBackend.mm', MAIN]
    if sorted(units) != sorted(n for n in files if n.endswith(('.cpp', '.mm'))):
        raise ValueError('Unexpected production translation units')

    def replace(name, old, new):
        if files[name].count(old) != 1:
            raise ValueError(f'Unexpected source context in {name}')
        files[name] = files[name].replace(old, new)

    # Both scheduler/arena geometry and the spilled KV page floor must agree.
    # Leave per-chunk rows, shaders, ABI headers, decode and all other families intact.
    layout = 'runtime/model/RuntimeArenas.hpp'
    line = b'inline constexpr uint32_t kPrefillGroupChunks = 4;'
    replace(layout, line, line + b"""
inline constexpr uint32_t prefillGroupChunks(const TargetLayout &layout) {
  return std::holds_alternative<Inkling2LoopLayout>(layout) ? 1u : kPrefillGroupChunks;
}""")
    replace(layout, b'result.prefillChunks = kPrefillGroupChunks;',
            b'result.prefillChunks = prefillGroupChunks(descriptor.target);')
    replace('runtime/engine/RuntimeResources.mm',
            b'constexpr uint32_t groupPages =\n      model::kPrefillGroupChunks *',
            b'const uint32_t groupPages =\n      model::prefillGroupChunks(config.model.target) *')
    return files, units, identity(files)


def release_assets(stage=None):
    """Read only the pinned engine tar. Copy only ordinary, explicitly listed files."""
    path, size, digest, _ = peer.FILES[0]
    expected = {d: ('dir',) for d in ('build', 'build/engine', 'm1')}
    seen = set()
    with path.open('rb') as raw:
        if (not stat.S_ISREG(path.lstat().st_mode) or path.stat().st_size != size or
                peer.sha256(raw) != digest):
            raise ValueError('Unverified qwen4m1 engine archive')
        raw.seek(0)
        with tarfile.open(fileobj=raw, mode='r:gz') as archive:
            for entry in peer.members(archive, False):
                name = entry.name
                if not entry.isfile() or name in seen or name not in ASSETS | {HEADER, ENGINE}:
                    raise ValueError(f'Unexpected release entry {name}')
                seen.add(name)
                with archive.extractfile(entry) as src:
                    if name == HEADER:
                        if src.read() != header(RELEASE_ID):
                            raise ValueError('Release header does not match the pinned runtime')
                    elif name == ENGINE:
                        check_binary(src.read(), RELEASE_ID)
                    else:
                        execute = entry.mode & 0o111
                        if stage:
                            out = stage / name
                            out.parent.mkdir(exist_ok=True, parents=True)
                            with out.open('xb') as dest:
                                shutil.copyfileobj(src, dest, 1024**2)
                            out.chmod(0o644 | execute)
                        else:
                            expected[name] = ('file', execute, entry.size, peer.sha256(src))
    if seen != ASSETS | {HEADER, ENGINE}:
        raise ValueError('Incomplete engine archive')
    return expected


def check_toolchain():
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        raise RuntimeError('Requires native Apple silicon macOS')
    for name in ('clang++', 'ar', 'ld'):
        if not os.access(BIN / name, os.X_OK):
            raise RuntimeError(f'Missing Command Line Tool {BIN / name}')
    for name in ('Foundation', 'Metal', 'IOKit', 'IOSurface'):
        if not (SDK / 'System/Library/Frameworks' / (name + '.framework')).is_dir():
            raise RuntimeError(f'Missing {name} in {SDK}')


def compile_host(work, stage, files, units, jobs):
    for name, data in files.items():
        if name.startswith('runtime/'):
            dst = work / name
            dst.parent.mkdir(exist_ok=True, parents=True)
            dst.write_bytes(data)
    (work / 'build/engine').mkdir(parents=True)
    shutil.copyfile(stage / HEADER, work / HEADER)
    env = dict(PATH=f'{BIN}:/usr/bin:/bin', LC_ALL='C', DEVELOPER_DIR=str(CLT),
               HOME=str(work), TMPDIR=str(work), ZERO_AR_DATE='1',
               CLANG_MODULE_CACHE_PATH=str(work / 'modules'))
    compiler = [BIN / 'clang++', '-isysroot', SDK]

    def run(args):
        subprocess.run(args, cwd=work, env=env, stdin=subprocess.DEVNULL, check=True)

    def compile_unit(name):
        obj = Path('build/engine') / Path(name).relative_to('runtime').with_suffix('.o')
        (work / obj.parent).mkdir(exist_ok=True, parents=True)
        flags = OBJCXX if name.endswith('.mm') else CXX
        include = ['-include', HEADER] if name == MAIN else []
        run(compiler + flags.split() + include + ['-MMD', '-MP', '-c', name, '-o', obj])
        return obj

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(compile_unit, u) for u in units]
        try:
            objects = [f.result() for f in futures]
        finally:
            for f in futures:
                f.cancel()
    library = 'build/engine/libsplash.a'
    run([BIN / 'ar', 'rcs', library, *objects[:-1]])
    run(compiler + OBJCXX.split() + [objects[-1], library] + LINK.split() + ['-o', stage / ENGINE])
    (stage / ENGINE).chmod(0o755)


def manifest(trial_id, binary_sha):
    record = dict(commit=UPSTREAM, original_source=RELEASE_ID, trial_source=trial_id,
                  prefill_group_chunks=1, chunk_rows=2048, sdk=str(SDK), flags=FLAGS,
                  release_tar_sha256=peer.FILES[0][2], binary_sha256=binary_sha)
    return (json.dumps(record, sort_keys=True, indent=2) + '\n').encode()


def verify_tree(root, trial_id, expected_sha256=None):
    for folder in (root, root / 'build', root / 'build/engine', root / 'm1'):
        peer.directory(folder)
    binary = root / ENGINE
    info = binary.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > 32 * 1024**2:
        raise ValueError('Invalid engine file')
    data = binary.read_bytes()
    check_binary(data, trial_id)
    sha = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError('Local build differs from the recorded SHA-256')
    expected = release_assets()
    expected[ENGINE] = ('file', 0o111, len(data), sha)
    for name, content in [(HEADER, header(trial_id)), ('TRIAL.json', manifest(trial_id, sha))]:
        expected[name] = ('file', 0, len(content), hashlib.sha256(content).hexdigest())
    peer.check_tree(root, expected)
    return sha


def verify_trial(expected_sha256=None):
    """Return isolated app path. Supply the digest printed at build time to pin local output."""
    _, _, trial_id = patched_sources()
    verify_tree(TRIAL, trial_id, expected_sha256)
    return TRIAL


def build(jobs):
    if os.path.lexists(TRIAL):
        return verify_trial()
    files, units, trial_id = patched_sources()
    check_toolchain()
    peer.download.check(peer.BASE, 1024**3)
    with tempfile.TemporaryDirectory(prefix='inkling-build-', dir=peer.BASE) as tmp:
        work, stage = Path(tmp) / 'src', Path(tmp) / 'app'
        stage.mkdir(mode=0o700)
        release_assets(stage)
        (stage / HEADER).parent.mkdir(exist_ok=True, parents=True)
        (stage / HEADER).write_bytes(header(trial_id))
        compile_host(work, stage, files, units, jobs)
        sha = hashlib.sha256((stage / ENGINE).read_bytes()).hexdigest()
        (stage / 'TRIAL.json').write_bytes(manifest(trial_id, sha))
        verify_tree(stage, trial_id, sha)
        peer.download.check(peer.BASE, 0)
        if os.path.lexists(TRIAL):
            raise FileExistsError(TRIAL)
        stage.rename(TRIAL)
    return TRIAL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-inputs', action='store_true')
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--build', action='store_true')
    parser.add_argument('--jobs', type=int, default=2, choices=range(1, 5))
    parser.add_argument('--expected-sha256', help='Pin the local executable with --check-only')
    args = parser.parse_args()
    if args.expected_sha256 and not args.check_only:
        parser.error('--expected-sha256 requires --check-only')
    if args.check_inputs:
        _, units, trial_id = patched_sources()
        check_toolchain()
        release_assets()
        print(f'Verified source {RELEASE_ID} and release assets. '
              f'Trial source {trial_id}, {len(units)} host files. No build requested.')
        return
    root = build(args.jobs) if args.build else verify_trial(args.expected_sha256)
    print(root)
    print((root / 'TRIAL.json').read_text(), end='')


if __name__ == '__main__':
    main()
