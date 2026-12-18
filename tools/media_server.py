"""Studio and model API on this Mac and its trusted private Wi-Fi subnet."""
import argparse
from contextlib import ExitStack
import errno
import json
import os
from pathlib import Path
from queue import Queue
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs

import qwen_api
import switch
from media_guard import ANIONEX_ID, LIMITS, DISK_RESERVE, Interrupted, UnreleasedWorker, check_assets, supervise
from run import ROOT, MODEL_ID

TASKS={'/v1/videos/generations':'video','/v1/svg/generations':'generate',
       '/v1/svg/vectorize':'vectorize','/v1/svg/edits':'edit','/v1/svg/preview':'preview'}
MODELS={'video':['wan2.1-1.3b'],'generate':[MODEL_ID,'nexora-vector-4bit'],
        'vectorize':['vtracer'],'edit':[MODEL_ID],'preview':['resvg']}
FILES={'svg':('art.svg','image/svg+xml'),'png':('art.png','image/png'),
       'mp4':('video.mp4','video/mp4'),'frames':('frames.zip','application/zip')}
STATIC={'/':('index.html','text/html; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8'),
        '/style.css':('style.css','text/css; charset=utf-8')}
TERMINAL={'completed','failed','cancelled'}
RESULT_BYTES=2*1024**3
HISTORY=64


def enable_anionex():
    """Register only if the separate installation is ready. Keep VTracer first."""
    check_assets('vectorize',{'model':ANIONEX_ID})
    if ANIONEX_ID not in MODELS['vectorize']:
        MODELS['vectorize'].append(ANIONEX_ID)


def installed_models():
    """The optional specialist never takes over auto tracing or triggers an install."""
    mode=os.getenv('STUDIO_ANIONEX','auto')
    if mode not in ('auto','0','1'):
        raise ValueError('STUDIO_ANIONEX must be auto, 0 or 1')
    if mode=='1' or (mode=='auto' and (ROOT/'models/anionex-unlimited-q8').is_dir()):
        try:
            enable_anionex()
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
            if mode=='1':
                raise
            print(f'Anionex unavailable. {error}',file=sys.stderr)


def video_shape(p):
    from media_wan import validate
    v=validate(p)
    return tuple(v[k] for k in ('width','height','frames','steps','vae_tile','export_frames','stream_projections'))+(v['guidance']>1,)


def checked(kind,p):
    if not isinstance(p,dict):
        raise ValueError('Expected a JSON object')
    shared={'model','profile','prompt'}
    fields={'video':{'negative_prompt','frames','width','height','fps','steps','guidance','sample_shift','seed','export_frames','vae_tile','stream_projections'},
            'generate':{'style','width','height','transparent','palette'},
            'preview':{'svg'},
            'vectorize':{'image','width','height','remove_background','simplify','monochrome','palette','style'},
            'edit':{'svg','width','height','palette','transparent','monochrome','simplify'}}
    if p.keys()-shared-fields[kind]:
        raise ValueError('Unsupported generation parameter for this endpoint')
    if p.get('model','auto') not in ['auto',*MODELS[kind]]:
        raise ValueError('Choose auto or a compatible backend')
    if p.get('profile','balanced') not in [*LIMITS,'automatic']:
        raise ValueError('Invalid memory profile')
    for key in ('prompt','style','image','svg'):
        if key in p and not isinstance(p[key],str):
            raise ValueError(f'{key} must be a string')
    for key in ('transparent','remove_background','simplify','monochrome'):
        if key in p and type(p[key])!=bool:
            raise ValueError(f'{key} must be a boolean')
    if kind in ('edit','preview') and not p.get('svg'):
        raise ValueError('Missing SVG source')
    if kind=='vectorize' and not p.get('image'):
        raise ValueError('Missing reference image')
    if kind=='vectorize' and p.get('model')==ANIONEX_ID and any(
            p.get(k) for k in ('prompt','palette','monochrome','remove_background','simplify','style')):
        raise ValueError('Anionex is image-only. Use VTracer for tracing options or edit the SVG after conversion.')
    if kind=='generate' and not p.get('prompt','').strip():
        raise ValueError('Describe the SVG to generate')
    if kind=='video':
        from media_wan import validate
        validate(p)
    elif kind in ('generate','edit','vectorize'):
        from media_svg import MAX_PREVIEW, _palette
        _palette(p)
        if any(k in p and (type(p[k])!=int or not 1<=p[k]<=65535) for k in ('width','height')):
            raise ValueError('Pixel dimensions must be integers from 1 to 65535')
        if p.get('width',1)*p.get('height',1)>MAX_PREVIEW:
            raise ValueError('Reduce dimensions for the preview buffer')
    return p


class Jobs:
    """One consumer. No model is loaded while waiting for an earlier worker to exit."""
    def __init__(self,router,root,*,supervisor=None):
        self.router,self.root=router,root
        self.supervise=supervisor or supervise
        self.lock=threading.RLock()
        self.records={}
        self.events={}
        self.queue=Queue()
        self.thread=threading.Thread(target=self.loop,name='studio-jobs')
        self.thread.start()

    def snapshot(self,key,cancel=False):
        with self.lock:
            r=self.records[key]
            if cancel and r['status'] not in TERMINAL:
                self.events[key].set()
                r['message']='Cancelling'
                if r['status']=='queued':
                    r.update(status='cancelled',message='Cancelled before launch',end=time.monotonic())
            elapsed=r.get('end',time.monotonic())-r.get('start',r['created'])
            row={k:v for k,v in r.items() if k not in {'created','start','end','shape','size'}}
            row.update(elapsed_s=round(elapsed,3),eta_s=None)
            if r['kind']=='video' and r['status']=='running':
                for old in reversed(self.records.values()):
                    if old['status']=='completed' and old.get('shape')==r['shape'] and 'end' in old:
                        remaining=old['end']-old['start']-elapsed
                        if remaining>0:
                            row['eta_s']=round(remaining,1)
                        break
            return row

    def expire(self):
        # Only private session artifacts. Already-open result descriptors stay readable on Darwin.
        size=count=0
        for key,r in reversed(list(self.records.items())):
            if key in self.events or 'end' not in r:
                continue
            size+=r.get('size',0)
            count+=1
            if count>HISTORY or size>RESULT_BYTES or time.monotonic()-r['end']>86400:
                shutil.rmtree(self.root/key)
                del self.records[key]

    def submit(self,kind,p):
        check_assets(kind,p)
        with self.lock:
            if self.router.stopped or not self.router.pending.acquire(blocking=False):
                raise BlockingIOError('Local model queue is full or shutting down')
            key=secrets.token_hex(16)
            try:
                folder=self.root/key
                self.expire()
                if shutil.disk_usage(self.root).free<DISK_RESERVE+64*1024**2:
                    raise MemoryError('Insufficient SSD space for job and reserve')
                folder.mkdir(mode=0o700)
                (folder/'request.json').write_text(json.dumps(p,ensure_ascii=False))
                self.events[key]=threading.Event()
                self.records[key]=dict(id=key,kind=kind,status='queued',progress=0,message='Waiting for model access',
                    created=time.monotonic(),files={},metadata={},error=None,
                    shape=video_shape(p) if kind=='video' else None)
                self.queue.put((key,self.router.observe_clock()))
                return self.snapshot(key)
            except Exception:
                self.events.pop(key,None)
                self.records.pop(key,None)
                shutil.rmtree(folder,ignore_errors=True)
                self.router.pending.release()
                raise

    def run(self,key,generation):
        r=self.records[key]
        root=self.root/key
        metrics={}
        def cancel():
            return (self.events[key].is_set() or self.router.stopped or
                    generation!=self.router.observe_clock())
        def progress(fraction,message):
            with self.lock:
                r.update(progress=min(.999,max(0.,fraction)),message=message)
        try:
            while not self.router.lock.acquire(timeout=.1):
                if cancel():
                    raise Interrupted('Cancelled while queued')
            try:
                if cancel():
                    raise Interrupted('Cancelled before launch')
                with self.lock:
                    r.update(status='running',start=time.monotonic(),message='Releasing previous model')
                t=time.monotonic()
                self.router.close()
                metrics['previous_unload_s']=time.monotonic()-t
                p=json.loads((root/'request.json').read_text())
                if cancel():
                    raise Interrupted('Cancelled')
                result=self.supervise(r['kind'],p,root,cancel,progress,metrics)
                files={fmt:f'/v1/jobs/{key}/result?format={fmt}' for fmt,(name,_) in FILES.items()
                       if (root/name).is_file()}
                if not files:
                    raise RuntimeError('No validated output')
                with self.lock:
                    if cancel():
                        raise Interrupted('Cancelled before publication')
                    r.update(status='completed',progress=1,message='Ready',files=files,
                             size=sum((root/FILES[k][0]).stat().st_size for k in files),
                             metadata=dict(result,monitor=metrics))
            except UnreleasedWorker:
                self.router.stopped=True
                raise
            finally:
                self.router.lock.release()
        except Exception as exc:
            with self.lock:
                if not isinstance(exc,UnreleasedWorker) and (isinstance(exc,Interrupted) or cancel()):
                    r.update(status='cancelled',message='Cancelled',metadata=dict(monitor=metrics))
                else:
                    r.update(status='failed',message='Generation stopped',error=str(exc)[:800],
                             metadata=dict(monitor=metrics))
        finally:
            # Private requests/logs (and incomplete files) do not belong to results.
            keep={FILES[k][0] for k in r['files']}
            try:
                for path in root.iterdir():
                    if path.name not in keep:
                        if path.is_dir():
                            shutil.rmtree(path)
                        else:
                            path.unlink(missing_ok=True)
            finally:
                with self.lock:
                    r['end']=time.monotonic()
                    self.events.pop(key,None)
                    self.router.pending.release()

    def loop(self):
        while True:
            item=self.queue.get()
            if item is None:
                return
            try:
                self.run(*item)
            except OSError as exc:
                print('Job cleanup failed:',exc,flush=True)

    def close(self):
        with self.lock:
            self.router.stopped=True
            for event in self.events.values():
                event.set()
            self.queue.put(None)
        self.thread.join()
        with self.router.lock:
            self.router.close()


class Studio(switch.Handler):
    def end_headers(self):
        policy="default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
        if getattr(self,'path',None)=='/':
            policy+="; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; media-src 'self'; connect-src 'self'"
        self.send_header('Content-Security-Policy',policy)
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.send_header('Referrer-Policy','same-origin' if getattr(self,'browser',False) else 'no-referrer')
        super().end_headers()

    def send_file(self,path,mime):
        size=path.stat().st_size
        first,last=0,size-1
        partial=self.headers.get('Range')
        if partial:
            match=re.fullmatch(r'bytes=(\d+)-(\d*)',partial)
            if not match:
                return self.error(416,'Invalid range')
            first=int(match[1])
            last=min(last,int(match[2])) if match[2] else last
            if not 0<=first<=last:
                return self.error(416,'Invalid range')
        self.close_connection=True
        self.send_response(206 if partial else 200)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(last-first+1))
        self.send_header('Cache-Control','no-store')
        self.send_header('Accept-Ranges','bytes')
        if partial:
            self.send_header('Content-Range',f'bytes {first}-{last}/{size}')
        if mime=='image/svg+xml':
            self.send_header('Content-Disposition','attachment; filename="art.svg"')
        self.end_headers()
        with path.open('rb') as f:
            f.seek(first)
            remaining=last-first+1
            while remaining and (chunk:=f.read(min(remaining,1024*256))):
                self.wfile.write(chunk)
                remaining-=len(chunk)

    def do_GET(self):
        if not self.local():
            return self.error(403,'Loopback clients only')
        if self.path in STATIC:
            name,mime=STATIC[self.path]
            return self.send_file(ROOT/'web/media'/name,mime)
        if self.path=='/v1/models':
            rows=[dict(id=m,object='model',created=0,owned_by='local',context_length=n,max_model_len=n)
                  for m,n in self.server.switch.contexts.items()]
            for models in MODELS.values():
                for model in models:
                    if all(x['id']!=model for x in rows):
                        rows.append(dict(id=model,object='model',created=0,owned_by='local'))
            for row in rows:
                row['capabilities']=(['chat'] if row['id'] in self.server.switch.contexts else [])+[
                    k for k,v in MODELS.items() if row['id'] in v]
                row['endpoints']=([switch.CHAT,switch.COUNT] if 'chat' in row['capabilities'] else [])+[
                    path for path,kind in TASKS.items() if kind in row['capabilities']]
            return self.reply(200,dict(object='list',data=rows))
        url=urlsplit(self.path)
        m=re.fullmatch(r'/v1/jobs/([a-f0-9]{32})(/result)?',url.path)
        if not m:
            return super().do_GET()
        try:
            job=self.server.jobs.snapshot(m[1])
            if not m[2]:
                return self.reply(200,job)
            if job['status']!='completed':
                return self.error(409,'No completed result')
            fmt=parse_qs(url.query).get('format',['mp4' if job['kind']=='video' else 'svg'])[0]
            if fmt not in job['files']:
                return self.error(404,'Unavailable format')
            name,mime=FILES[fmt]
            return self.send_file(self.server.jobs.root/m[1]/name,mime)
        except (KeyError,FileNotFoundError):
            return self.error(404,'Unknown job')

    def do_POST(self):
        if self.path in (switch.CHAT,switch.COUNT):
            return super().do_POST()
        if not self.local():
            return self.error(403,'Loopback clients only')
        m=re.fullmatch(r'/v1/jobs/([a-f0-9]{32})/cancel',self.path)
        if m:
            try:
                return self.reply(200,self.server.jobs.snapshot(m[1],cancel=True))
            except KeyError:
                return self.error(404,'Unknown job')
        if self.path not in TASKS:
            return self.error(404,'Unknown endpoint')
        lengths=self.headers.get_all('Content-Length',[])
        if (self.headers.get_content_type()!='application/json' or 'Transfer-Encoding' in self.headers
                or len(lengths)!=1 or not re.fullmatch(r'[0-9]{1,9}',lengths[0])):
            return self.error(400,'Send JSON with a single Content-Length')
        if int(lengths[0])>32*1024**2:
            return self.error(413,'Upload exceeds the 32 MiB request buffer')
        if not self.server.upload.acquire(blocking=False):
            return self.error(429,'Another upload is in progress')
        try:
            kind=TASKS[self.path]
            data=self.rfile.read(int(lengths[0]))
            if len(data)!=int(lengths[0]):
                raise ValueError('Interrupted upload')
            p=checked(kind,json.loads(data))
            return self.reply(202,self.server.jobs.submit(kind,p))
        except (ValueError,RecursionError,OverflowError) as exc:
            return self.error(400,str(exc))
        except BlockingIOError as exc:
            return self.error(429,str(exc))
        except (MemoryError,OSError,RuntimeError) as exc:
            return self.error(503,str(exc))
        finally:
            self.server.upload.release()


class WifiStudio(qwen_api.WifiAccess, Studio):
    browser=True

    def wifi_allowed(self):
        # Match the entire original path. Never forward arbitrary local routes.
        if super().wifi_allowed():
            return True
        if self.command=='GET':
            return self.path in STATIC or bool(re.fullmatch(
                r'/v1/jobs/[a-f0-9]{32}(?:/result(?:\?format=(?:svg|png|mp4|frames))?)?',self.path))
        return self.command=='POST' and (self.path in TASKS or bool(re.fullmatch(
            r'/v1/jobs/[a-f0-9]{32}/cancel',self.path)))


def network_options(argv):
    parser=argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--local', action='store_true',help='Mac only, never open a Wi-Fi socket')
    group.add_argument('--wifi', action='store_true',help='require a private Wi-Fi address or exit')
    args,rest=parser.parse_known_args(argv)
    if any(opt in rest for opt in ('--help','-h')):
        print(__doc__)
        print('Wi-Fi is enabled when a private address is available. Use ./run.sh key for access.')
        parser.print_help()
    return args,rest


def listeners(stack,options,port):
    try:
        mac=stack.enter_context(ThreadingHTTPServer((switch.HOST,port),Studio))
    except OSError as error:
        if error.errno==errno.EADDRINUSE:
            raise RuntimeError(f'Port {port} is busy. Save any results and stop the previous launcher '
                               'with Control-C, or choose another port with --port.') from error
        raise
    servers=[mac]
    if options.local:
        return servers
    try:
        interface=qwen_api.wifi_interface()
    except (ValueError,OSError,subprocess.SubprocessError) as error:
        if options.wifi:
            raise
        print(f'Wi-Fi unavailable. Mac only until restart. {error}',file=sys.stderr)
        return servers
    # A bad key or bind error must never produce a listener without authentication.
    key=qwen_api.api_key(create=True)
    servers.append(stack.enter_context(qwen_api.WifiServer(interface,port,key,handler=WifiStudio)))
    return servers


def main(argv=None):
    os.umask(0o077)
    options,rest=network_options(argv)
    port,router=switch.configure(rest)
    installed_models()
    def stop(*_):
        router.stopped=True
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,stop)
    with ExitStack() as stack:
        servers=listeners(stack,options,port)
        root=stack.enter_context(tempfile.TemporaryDirectory(prefix='studio-',dir=ROOT/'.deps'))
        jobs=Jobs(router,Path(root))
        stack.callback(jobs.close)
        upload=threading.Lock()
        for server in servers:
            server.jobs,server.upload=jobs,upload
        print('Chat     '+'  ·  '.join(f'{name} ({ctx:,})' for name,ctx in router.contexts.items()))
        print('Media    '+'  ·  '.join(dict.fromkeys(m for ids in MODELS.values() for m in ids)))
        print(f'Mac      http://{switch.HOST}:{port}/v1   Studio http://{switch.HOST}:{port}/')
        if len(servers)>1:
            lan=servers[1]
            base=f'http://{lan.server_address[0]}:{port}'
            print(f'Wi-Fi    {base}/v1   Studio {base}/   ({lan.subnet})')
            print('API bearer key: ./run.sh key   ·   Browser login: studio with the same key')
            print('HTTP is unencrypted. Use trusted private Wi-Fi only. Add --local for this Mac only.')
        else:
            print('Mac only. No Wi-Fi listener.')
        print('Models load on demand. Press Control-C to stop.',flush=True)
        qwen_api.serve(router,servers)

if __name__=='__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f'Studio: {error}')
