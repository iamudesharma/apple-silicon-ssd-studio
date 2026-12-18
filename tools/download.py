"""Fetch a pinned pair without using a second Hugging Face cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import time
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

REV = '3260a77d6f04ad2a5b227b1915b6a1d148140fad'
ROOT = 'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/'+REV+'/UD-IQ2_XXS/'
FILES = [
    ('Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf', 11876524128,
     'a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b'),
    ('Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf', 11520258240,
     '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4')
]
DRAFT_REV = '708b723b9230719d50621876677a5f0c99dd85eb'
DRAFT_ROOT = 'https://huggingface.co/dymoo/Qwen4-35B-A3B-DFlash2/resolve/'+DRAFT_REV+'/gguf/'
DRAFT = ('Qwen4-35B-A3B-DFlash2-attn_mix-Q8_0.gguf', 431124064,
         '89282031f49476e02d004559fad160a18e222f79d3306cf66e3f1818ba25ac7e')
RESERVE = 16 * 1024**3


def size(p):
    return p.stat().st_size if p.is_file() else 0


def check(folder, need):
    if shutil.disk_usage(folder).free < need + RESERVE:
        raise SystemExit('Stopping to keep 16 GiB free. Run again later to resume.')


CHUNK = 96 * 1024**2


def pending(folder, name, n):
    if (folder/name).exists():
        return []
    tmp = folder/(name+'.partial')
    record = folder/(name+'.ranges')
    if record.exists() and tmp.exists():
        past = {int(x) for x in record.read_text().splitlines() if x.isdecimal()}
        return [i for i in range(0,n,CHUNK) if i not in past or size(tmp)<min(n,i+CHUNK)]
    # A contiguous prefix from a one-connection download can be resumed too.
    return list(range(size(tmp)//CHUNK*CHUNK,n,CHUNK))


def fetch(folder, name, n, digest, workers, base=ROOT):
    path = folder/name
    tmp = folder/(name+'.partial')
    record = folder/(name+'.ranges')
    todo = pending(folder,name,n)
    if todo:
        if not record.exists() or not tmp.exists():
            record.write_text(''.join(f'{x}\n' for x in range(0,todo[0],CHUNK)))
        stop = threading.Event()
        with tmp.open('r+b' if tmp.exists() else 'w+b') as f:
            def get(start):
                end = min(n,start+CHUNK)
                for retry in range(4):
                    if stop.is_set():
                        return
                    cmd = ['curl', '-fLsS', '--connect-timeout','30', '--speed-limit','1024',
                           '--speed-time','90', '--max-filesize',str(end-start),
                           '--range',f'{start}-{end-1}',base+name]
                    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
                        pos = start
                        try:
                            while block := proc.stdout.read(2**20):
                                if stop.is_set():
                                    proc.terminate()
                                    return
                                check(folder,workers*2**20)
                                if pos+len(block)>end or os.pwrite(f.fileno(),block,pos)!=len(block):
                                    raise ValueError('unexpected range or short write')
                                pos += len(block)
                        except BaseException:
                            proc.terminate()
                            stop.set()
                            raise
                        if proc.wait()==0 and pos==end:
                            return
                    time.sleep(2**retry)
                stop.set()
                raise RuntimeError(f'failed range {start}-{end-1}, rerun to resume')

            with ThreadPoolExecutor(max_workers=workers) as pool, record.open('a') as log:
                jobs = {pool.submit(get,x):x for x in todo}
                for i,job in enumerate(as_completed(jobs)):
                    job.result()
                    if not stop.is_set():
                        print(jobs[job],file=log,flush=True)
                        if i%8==0:
                            print(name, 'ranges',i+1,'/',len(todo),flush=True)
            os.fsync(f.fileno())
    source = path if path.exists() else tmp
    with source.open('rb') as f:
        h = hashlib.sha256()
        while data := f.read(4*2**20):
            h.update(data)
    if size(source) != n or h.hexdigest() != digest:
        raise SystemExit(f'Unverified file {source}, got {size(source)} bytes, {h.hexdigest()}')
    if source == tmp:
        os.replace(tmp,path)
    print('SHA256 verified', digest, path, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--draft-only', action='store_true', help='fetch only the optional Q8_0 DFlash2 drafter')
    parser.add_argument('--workers',default=8,type=int,choices=range(1,13))
    parser.add_argument('folder', nargs='?', type=Path, default=Path('models'))
    args = parser.parse_args()
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=True)
    files, base = ([DRAFT], DRAFT_ROOT) if args.draft_only else (FILES, ROOT)
    check(folder,sum(min(n-start,CHUNK) for name,n,_ in files for start in pending(folder,name,n)))
    for file in files:
        fetch(folder,*file,args.workers,base)
