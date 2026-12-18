"""Check pinned GGUF identities using the verified frontend's offline assembly."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

from prepare_peer import APP, BASE, DRAFT, INK_DRAFT, verify
from peer_models import TARGETS


PREPARE = """
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from install import paths
paths.BINARY=Path(sys.argv[2])
from install.local import prepare_local_model
print(prepare_local_model(sys.argv[3],draft=sys.argv[4],language_only=True))
"""


def check_record(record, target, path):
    expected = {str(path if target.key=='inkling' else path.parent/name):(size,sha)
                for name,size,sha in target.files}
    seen = set()
    for name,item in record['files'].items():
        if not name.startswith('target/'):
            continue
        source = item['path']
        if (source not in expected or source in seen or
                (item['bytes'],item['digest']) != expected[source]):
            raise ValueError('unexpected target or changed GGUF digest in model metadata')
        s = Path(source).stat()
        if (s.st_size,s.st_mtime_ns,s.st_ctime_ns)!=(item['bytes'],item['mtime_ns'],item['ctime_ns']):
            raise ValueError('target changed while preparing model metadata')
        seen.add(source)
    if seen != expected.keys():
        raise ValueError('missing target in model metadata')


def prepare(target,path,metadata):
    """Caller first authenticates the release and holds the exclusive peer lock."""
    frontend=APP/'frontend'
    draft=DRAFT if target.key=='qwen4' else INK_DRAFT
    with tempfile.TemporaryDirectory(dir=BASE,prefix='prepare-meta-') as home:
        env=dict(PATH='/usr/bin:/bin:/usr/sbin:/sbin',HOME=home,TMPDIR=home+'/',
                 SPLASH_DATA_DIR=str(metadata), HF_HOME=home+'/hf',HF_HUB_OFFLINE='1')
        command=[str(frontend/'python/bin/python3'),'-I','-B','-c',PREPARE,
                 str(frontend),str(APP/'build/splash'),str(path),str(draft)]
        result=subprocess.run(command,env=env,cwd=home,check=True,text=True,
                              stdout=subprocess.PIPE,timeout=240)
        assembly=Path(result.stdout.strip()).resolve(strict=True)
        if not assembly.is_relative_to(metadata.resolve()/'models'):
            raise ValueError('assembly outside private metadata directory')
        record=json.loads((assembly/'model.json').read_text())
        check_record(record,target,path)
        return assembly


if __name__=='__main__':
    import fcntl
    from run_peer import private_cache
    with (BASE/'peer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name,target in TARGETS.items():
            verify(name)
            print(name,prepare(target,target.validate(),private_cache(BASE/'peer-metadata',metadata=True)),flush=True)
