"""Install one pinned media checkpoint without an extra HF cache or resident conversion."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import download

ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'models'/'wan-2.1-lowmem'
MANIFEST=json.loads(Path(__file__).with_name('wan-checkpoint.json').read_text())
NEXORA=ROOT/'models'/'nexora-vector-4bit'
NEXORA_MANIFEST=json.loads(Path(__file__).with_name('nexora-checkpoint.json').read_text())


def check_install(model=MODEL,manifest=MANIFEST):
    for name,n,_ in manifest['files']:
        path=model/name
        if path.is_symlink() or not path.is_file() or path.stat().st_size!=n:
            command='install-video' if model==MODEL else 'install-nexora'
            raise ValueError(f'Uninstalled or incomplete {name}. Run ./studio.sh {command}')


def verify(model,manifest):
    """Offline integrity audit. Only one 4 MiB chunk is hashed at a time."""
    check_install(model,manifest)
    for name,n,expected in manifest['files']:
        digest=hashlib.sha256() if len(expected)==64 else hashlib.sha1(f'blob {n}\0'.encode())
        with (model/name).open('rb') as f:
            for block in iter(lambda:f.read(4*1024**2),b''):
                digest.update(block)
        if digest.hexdigest()!=expected:
            raise ValueError(f'Integrity check failed for {name}')
    print(manifest['repo'],manifest['revision'],sum(n for _,n,_ in manifest['files']),'bytes verified')


def install(model,manifest):
    base=f"https://huggingface.co/{manifest['repo']}/resolve/{manifest['revision']}/"
    model.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (model/'.install.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        download.check(model,sum(max(0,n-download.size(model/name)-download.size(model/(name+'.partial')))
                                 for name,n,h in manifest['files']))
        for name,n,h in manifest['files']:
            dest=model/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            if len(h)==64:
                download.fetch(dest.parent,dest.name,n,h,4,base+name[:-len(dest.name)])
                continue
            if dest.exists():
                data=dest.read_bytes() if dest.stat().st_size==n else b''
            else:
                data=subprocess.check_output(['curl','-fsSL','--retry','3','--max-filesize',str(n),
                                              '--max-time','180',base+name])
            if len(data)!=n or hashlib.sha1(f'blob {n}\0'.encode()+data).hexdigest()!=h:
                raise ValueError(f'Git blob integrity check failed for {name}')
            if not dest.exists():
                with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
                    f.write(data)
                os.replace(f.name,dest)
            print('Git blob verified',name,flush=True)
        check_install(model,manifest)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--nexora',action='store_true')
    parser.add_argument('--verify',action='store_true',help='check all hashes locally without downloading')
    args=parser.parse_args()
    action=verify if args.verify else install
    action(*((NEXORA,NEXORA_MANIFEST) if args.nexora else (MODEL,MANIFEST)))
