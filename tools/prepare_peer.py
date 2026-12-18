"""Stage the pinned qwen4m1 peer and its RadixArk draft without installing or running them."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path, PurePosixPath
import stat
import tarfile
import tempfile

if __package__:
    from . import download
else:
    import download


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / '.deps/research'
PREBUILT = BASE / 'prebuilt'
APP = PREBUILT / 'app'
DRAFT = BASE / 'RadixArk-DFlash2'
INK_DRAFT = BASE / 'Inkling-2-Mini-DFlash2'
INK_URL = ('https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/resolve/'
           '4f9088ea66c21f2b99ed657d1941c306b03e84d2/')
INK_FILES = (
    (INK_DRAFT/'config.json',1311,'d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa',INK_URL),
    (INK_DRAFT/'model.safetensors',989975616,
     '217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee',INK_URL),
)

# Both GitHub digests match install.sh at c21e1663c9a51c0ae3fc770c61645f47c4341eeb.
ENGINE = 'qwen4m1-arm64.tar.gz'
FRONTEND = 'splash-1.8.0-m1-arm64-macos26'
DRAFT_URL = ('https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/'
             '162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/')
FILES = (
    (PREBUILT / ENGINE, 44282845,
     '55d06c57c373cb453ce4763e8a61994bf4ffee060a3cfdd4b5578b5dbb557c6a',
     'https://github.com/semsturgut/qwen4m1/releases/download/v2.0.0/'),
    (PREBUILT / (FRONTEND + '.tar.gz'), 132219314,
     'b9769f297f63d2bdad450464a9e56fdca4838e1800523083c9d513820bd8d377',
     'https://github.com/paperniuk/splash/releases/download/1.8.0-m1/'),
    (DRAFT / 'config.json', 2072,
     '62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f', DRAFT_URL),
    (DRAFT / 'model.safetensors', 790326352,
     '50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d', DRAFT_URL),
)
# Measured expanded file sizes plus space for allocation rounding and directories.
STAGING_BYTES = 573874450 + 12000 * 16384


def sequential_read(stream):
    """Avoid retaining a multi-GB integrity scan in the macOS file cache."""
    if hasattr(fcntl,'F_NOCACHE'):
        try:
            fcntl.fcntl(stream.fileno(),fcntl.F_NOCACHE,1)
        except OSError:
            pass  # Advisory only. Read and verify every byte either way.


def sha256(stream):
    h = hashlib.sha256()
    while block := stream.read(1024 * 1024):
        h.update(block)
    return h.hexdigest()


def directory(path, create=False):
    if create:
        path.mkdir(exist_ok=True)
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError(f'Expected a real directory at {path}')


def inputs(fetch=False, workers=4, model='qwen4'):
    draft,files=(INK_DRAFT,FILES[:2]+INK_FILES) if model=='inkling' else (DRAFT,FILES)
    if not hasattr(tarfile, 'data_filter'):
        raise RuntimeError('Use Python 3.12 or newer for safe archive filtering')
    if fetch:
        download.check(ROOT, 0)
    for folder in (ROOT / '.deps', BASE, PREBUILT, draft):
        directory(folder, create=fetch)
    allowed = {path.name + suffix for path, *_ in files if path.parent == draft
               for suffix in ('', '.ranges')}
    for path in draft.iterdir():
        # download.py can leave a range log alongside a completed file.
        if path.name not in allowed or not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError(f'Unexpected draft entry {path}')

    missing = []
    for path, size, digest, url in files:
        if fetch and not os.path.lexists(path):
            missing.append((path, size, digest, url))
            continue
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise ValueError(f'Wrong type or size for {path}')
        with path.open('rb') as src:
            if size>=256*1024**2:
                sequential_read(src)
            if sha256(src) != digest:
                raise ValueError(f'SHA-256 mismatch for {path}')
    if missing:
        need = sum(size for _, size, *_ in missing)
        download.check(BASE, need + (0 if os.path.lexists(APP) else STAGING_BYTES))
        for path, size, digest, url in missing:
            # Private scratch prevents a stale .partial or .ranges from redirecting a write.
            # A same-volume link publishes a verified file only if its name is still free.
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                download.fetch(Path(tmp), path.name, size, digest, workers, url)
                os.link(Path(tmp) / path.name, path)


def members(archive, frontend):
    for member in archive:
        name = PurePosixPath(member.name)
        if not name.parts or name.is_absolute() or '..' in name.parts or str(name) != member.name:
            raise ValueError(f'Unsafe archive path {member.name!r}')
        if frontend:
            if name.parts[0] != FRONTEND:
                raise ValueError(f'Unexpected frontend root {name}')
            name = PurePosixPath('frontend', *name.parts[1:])
        if member.issym():
            # The release has four relative links to siblings inside the Python tree.
            if member.linkname in ('', '.', '..') or '/' in member.linkname:
                raise ValueError(f'Unsafe link at {name}')
        elif not (member.isdir() or member.isfile()):
            raise ValueError(f'Unexpected archive type at {name}')
        yield member.replace(name=str(name))


def archive_manifest():
    """Derive each expected path, SHA-256, executable bits and link target from the verified archives."""
    manifest = {}
    directories = set()
    for path, *_ in FILES[:2]:
        with tarfile.open(path, 'r:gz') as archive:
            for member in members(archive, path.name != ENGINE):
                name = member.name
                if name in manifest:
                    raise ValueError(f'Duplicate archive entry {name}')
                directories.update(str(p) for p in PurePosixPath(name).parents if p.parts)
                if member.isdir():
                    manifest[name] = ('dir',)
                elif member.issym():
                    manifest[name] = ('link', member.linkname)
                else:
                    with archive.extractfile(member) as src:
                        manifest[name] = ('file', member.mode & 0o111, member.size, sha256(src))
    # Engine tar omits parent directory records.
    for name in directories:
        if manifest.setdefault(name, ('dir',)) != ('dir',):
            raise ValueError(f'Invalid parent directory {name}')
    return manifest


def check_tree(root, manifest):
    directory(root)
    expected = manifest.copy()

    def walk(folder):
        for path in folder.iterdir():
            name = path.relative_to(root).as_posix()
            if name not in expected:
                raise ValueError(f'Unlisted staged entry {path}')
            info = path.lstat()
            mode = info.st_mode
            if stat.S_ISLNK(mode):
                actual = ('link', os.readlink(path))
            elif stat.S_ISDIR(mode):
                actual = ('dir',)
            elif stat.S_ISREG(mode) and info.st_nlink == 1 and not (mode & 0o6022):
                with path.open('rb') as src:
                    actual = ('file', mode & 0o111, info.st_size, sha256(src))
            else:
                raise ValueError(f'Unsafe staged entry {path}')
            if expected.pop(name) != actual:
                raise ValueError(f'Unexpected or changed staged entry {path}')
            if actual == ('dir',):
                walk(path)

    walk(root)
    if expected:
        raise ValueError(f'Missing staged entry {root / min(expected)}')


def verify(model='qwen4'):
    """Read-only launch guard. Raises if the peer, draft or archive manifest differs."""
    inputs(model=model)
    check_tree(APP, archive_manifest())


def prepare(workers,model='qwen4'):
    inputs(fetch=True, workers=workers, model=model)
    manifest = archive_manifest()
    if os.path.lexists(APP):
        check_tree(APP, manifest)
        return
    download.check(PREBUILT, STAGING_BYTES)
    with tempfile.TemporaryDirectory(dir=PREBUILT) as tmp:
        stage = Path(tmp) / 'app'
        stage.mkdir()
        # Use a second forward pass. Hashing and extracting each member in turn
        # would repeatedly rewind the compressed stream.
        for path, *_ in FILES[:2]:
            with tarfile.open(path, 'r:gz') as archive:
                for member in members(archive, path.name != ENGINE):
                    download.check(stage, member.size + 16384)
                    archive.extract(member, stage, filter='data')
        check_tree(stage, manifest)
        if os.path.lexists(APP):
            raise FileExistsError(APP)
        stage.rename(APP)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=('qwen4','inkling'),default='qwen4')
    parser.add_argument('--verify-target',action='store_true',help='verify the GGUF layout and full SHA-256')
    parser.add_argument('--inkling-file',type=Path)
    parser.add_argument('--check-only', action='store_true', help='verify existing files offline, without writes')
    parser.add_argument('--workers', type=int, choices=range(1, 13), default=4)
    args = parser.parse_args()
    try:
        if args.check_only:
            verify(args.model)
        else:
            prepare(args.workers,args.model)
        if args.verify_target:
            from peer_models import TARGETS
            print('Verified target', TARGETS[args.model].validate(args.inkling_file,digest=True))
    except (OSError, ValueError, RuntimeError, tarfile.TarError) as error:
        raise SystemExit(f'Peer verification failed: {error}') from None
    print(f'Verified qwen4m1 v2.0.0, Splash-M1 1.8.0-m1 and {args.model} DFlash2 in {BASE}')
