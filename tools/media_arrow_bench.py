"""Private, one-fixture Studio trial. Does not register a model in a running Studio.

Uses Studio's real HTTP handler, serialized queue, child monitor and static SVG gate.
Resident and raw controls stay private. The Studio trial uses its opt-in SSD adapter.
"""
import argparse
import base64
from collections import deque
import fcntl
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import urllib.request

import media_guard as guard
from run import ROOT
from media_anionex import REV, SRC, PYTHON, MODEL, PIN, check_pair

ID = 'anionex-q8-arrow-test'
STREAM_ID = 'anionex-q8-ssd-arrow-test'
FIXTURE = ROOT/'results/media/arrow/logo.png'
SHA = '3bf8134a85d58bccdedfa50da7a5297d91f9e9c241f4e4206c6bf2ec6927578d'
# Allow for Q8 weights, vision attention, import/Metal overhead and OS headroom.
ADMISSION = 6400


def check_image(p):
    image = p['image']
    prefix = 'data:image/png;base64,'
    if not image.startswith(prefix) or len(image) > 128*1024:
        raise ValueError('Use the arrow PNG only')
    raw = base64.b64decode(image[len(prefix):],validate=True)
    if hashlib.sha256(raw).hexdigest() != SHA or p.get('prompt'):
        raise ValueError('This evaluation accepts only the fixed synthetic logo')
    return raw


def q8_worker(kind,p,folder,budget,progress,control):
    if kind != 'vectorize' or p.get('model') not in (ID,STREAM_ID) or control or budget != guard.LIMITS['performance']:
        raise ValueError('Unexpected trial request')
    raw = check_image(p)
    for k in ('XDG_DATA_HOME','HF_HOME','XDG_CACHE_HOME','MPLCONFIGDIR'):
        os.environ[k] = str(folder/k)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
                      DO_NOT_TRACK='1',HF_DATASETS_OFFLINE='1')
    t = time.monotonic()
    progress(.06,'Loading isolated MLX runtime')
    sys.path.insert(0,str(SRC/'src'))
    import mlx.core as mx
    mx.set_cache_limit(32*1024**2)
    reserve = budget - 1_000_000_000
    mx.set_memory_limit(min(mx.get_memory_limit(),reserve))
    mx.reset_peak_memory()
    from unlimited_svg_mlx import UnlimitedSVG
    from PIL import Image
    import media_svg as svg
    imported = time.monotonic()
    details = dict(model=p['model'],revision=PIN['revision'],runner=REV,streaming=False,import_s=imported-t)
    def update(row):
        details.update(tokens=row['tokens'],ttft_s=row['ttft'],decode_tps=row['tokens_per_second'])
        progress(.65,f"Decoding token {row['tokens']}")
    try:
        with Image.open(BytesIO(raw),formats=['PNG']) as image:
            if p['model']==STREAM_ID:
                import media_anionex
                progress(.15,'Indexing Q8 shards')
                generated = media_anionex.generate(MODEL,folder,image,budget,progress,update,details)
            else:
                progress(.15,'Loading native Q8 weights')
                model = UnlimitedSVG(precision='q8',model_dir=MODEL,archive_dir=folder/'private-archive')
                mx.synchronize()
                loaded = time.monotonic()
                details.update(load_s=loaded-imported,mlx_loaded_bytes=mx.get_active_memory())
                progress(.35,'Encoding reference image')
                generated = model.generate(image,temperature=0.0,seed=42,progress=update)
                mx.synchronize()
                details.update(generation_s=time.monotonic()-loaded,mlx_peak_bytes=mx.get_peak_memory())
    finally:
        (folder/'inference.json').write_text(json.dumps(details,indent=2,allow_nan=False))
    if details['mlx_peak_bytes']>reserve:
        raise MemoryError('MLX reserve crossed')
    progress(.90,'Checking static SVG')
    # No resize, background removal, label repair or rendering of raw model output.
    safe = svg.finalize(generated,{})
    png = svg.preview(safe)
    (folder/'art.svg').write_text(safe)
    (folder/'art.png').write_bytes(png)
    return details


def wait_for_memory(need,seconds):
    until = time.monotonic()+seconds
    first = None
    last = 0
    while True:
        s = guard.host()
        try:
            guard.check_host(s,s,deque(maxlen=16))
            if s['available_mib'] >= need:
                if not seconds or (first and s['swapout_mib']==first['swapout_mib']
                                   and s['compressed_mib']<=first['compressed_mib']+128):
                    return s
                first = s
            else:
                first = None
        except MemoryError:
            first = None
        if time.monotonic()>=until:
            raise MemoryError(f"Awaiting normal pressure and {need} MiB, found {s['available_mib']} MiB")
        if time.monotonic()-last>=45:
            last=time.monotonic()
            print('Waiting for',need,'MiB, available',s['available_mib'],'pressure',s['pressure'],flush=True)
        time.sleep(4)


def trial(args,folder,report):
    import media_server as studio
    from switch import Switch
    q8 = args.backend != 'vtracer'
    integrated = args.backend=='anionex-studio'
    model_id = ID
    if q8:
        check_pair()
    need = ADMISSION if q8 else 1280
    if args.backend=='anionex-stream' or integrated:
        import media_anionex
        need = media_anionex.ADMISSION
        model_id = guard.ANIONEX_ID if integrated else STREAM_ID
    report['min_available_mib']=need
    payload = dict(image='data:image/png;base64,'+base64.b64encode(FIXTURE.read_bytes()).decode(),
                   profile='performance')
    if q8:
        payload.update(model=model_id)
    check_image(payload)
    def execute(kind,p,private,cancel,progress,metrics):
        if kind!='vectorize' or p!=payload:
            raise ValueError('Only the fixed test request is allowed')
        program=(PYTHON,Path(__file__).resolve()) if q8 and not integrated else None
        try:
            return guard.supervise(kind,p,private,cancel,progress,metrics,
                                   worker_program=program,min_available_mib=need)
        finally:
            for name in ('samples.jsonl','worker.log','inference.json'):
                file=private/name
                if file.exists() and file.stat().st_size<=8*1024**2:
                    shutil.copyfile(file,folder/name)
    report['preflight']=wait_for_memory(need,args.wait)
    router = Switch(16384,'balanced')
    class QuietStudio(studio.Studio):
        def log_message(self,*args):
            pass
    if integrated:
        studio.enable_anionex()
    elif q8:
        studio.MODELS['vectorize'].append(model_id)
    try:
        with studio.ThreadingHTTPServer(('127.0.0.1',0),QuietStudio) as server, \
             tempfile.TemporaryDirectory(dir=ROOT/'.deps') as root:
            server.switch=router
            server.jobs=studio.Jobs(router,Path(root),supervisor=execute)
            server.upload=threading.Lock()
            thread=threading.Thread(target=server.serve_forever,args=(.05,),daemon=True)
            thread.start()
            api='http://127.0.0.1:'+str(server.server_port)
            http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            def request(path,body=None,binary=False):
                req=urllib.request.Request(api+path, None if body is None else json.dumps(body).encode(),
                                          {'Content-Type':'application/json'})
                with http.open(req,timeout=20) as r:
                    return r.read() if binary else json.load(r)
            try:
                start=time.monotonic()
                job=request('/v1/svg/vectorize',payload)
                key=job['id']
                url='/v1/jobs/'+key
                sent=None
                previous=None
                while job['status'] not in studio.TERMINAL:
                    job=request(url)
                    if job['message']!=previous:
                        previous=job['message']
                        print(round(time.monotonic()-start,3),previous,flush=True)
                    if (args.cancel and sent is None and job['status']=='running'
                            and previous.startswith('Decoding token' if q8 else 'Tracing geometry')):
                        sent=time.monotonic()
                        report['cancel_at']=previous
                        request(url+'/cancel',{})
                    if job['status'] not in studio.TERMINAL:
                        time.sleep(.01 if args.cancel else .03)
                report['terminal_s']=time.monotonic()-start
                if job['status']=='completed':
                    for fmt in ('svg','png'):
                        (folder/('art.'+fmt)).write_bytes(request(job['files'][fmt],binary=True))
                report['e2e_s']=time.monotonic()-start
                deadline=time.monotonic()+8
                while key in server.jobs.events and time.monotonic()<deadline:
                    time.sleep(.01)
                report['job']=request(url)
                remaining=sorted(x.name for x in (Path(root)/key).iterdir())
                report['retained']=remaining
                if sent is not None:
                    report['cancel_cleanup_s']=time.monotonic()-sent
                with (guard.BASE/'peer.lock').open('a') as lock:
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        report['peer_lock_released']=False
                    else:
                        report['peer_lock_released']=True
                metrics=job['metadata']['monitor']
                if job['status']!=('cancelled' if args.cancel else 'completed'):
                    raise RuntimeError(job['error'] or 'Unexpected terminal state')
                if (remaining != ([] if args.cancel else ['art.png','art.svg'])
                        or not metrics.get('process_group_released') or metrics['swapout_delta_mib']!=0
                        or not report['peer_lock_released'] or key in server.jobs.events
                        or (args.cancel and (not sent or job['files']))):
                    raise RuntimeError('Failed guard or cleanup check')
            finally:
                server.shutdown()
                thread.join()
                server.jobs.close()
        report['root_removed']=not Path(root).exists()
    finally:
        if q8:
            studio.MODELS['vectorize'].remove(model_id)


def main():
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('backend',choices=['vtracer','anionex','anionex-stream','anionex-studio'])
    cli.add_argument('--wait',type=int,default=0)
    cli.add_argument('--cancel',action='store_true')
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    report=dict(backend=args.backend,fixture_sha256=SHA,cancellation_test=args.cancel)
    try:
        trial(args,args.out,report)
    except Exception as e:
        report['error']=str(e)
        raise
    finally:
        (args.out/'trial.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if sys.argv[1:2]==['vectorize']:
        from media_worker import main as worker_main
        worker_main(q8_worker)
    else:
        main()
