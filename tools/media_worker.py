"""Private job process. Started by media_guard with a process group and a byte budget."""
import base64
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import zipfile
import xml.etree.ElementTree as ET

from bench import call, snapshot, wait_for_server
from budgets import MIB
from media_guard import ANIONEX_ID, host
from run import MODEL_ID, ROOT
from switch import ephemeral_port


def watch_parent(pid):
    while True:
        if os.getppid()!=pid:
            # Only our private process group, including the local model or FFmpeg.
            if os.getpgrp()==os.getpid():
                os.killpg(os.getpgrp(),signal.SIGKILL)
            os._exit(1)
        time.sleep(.25)


def qwen(prompt,folder,budget,progress):
    state=host()
    if state['available_mib']<4608 or state['pressure']!=1:
        raise MemoryError('The native Qwen SVG pass needs normal pressure and at least 4608 MiB reclaimable.')
    if len(prompt)>32768*12:
        raise ValueError('SVG prompt too large for native Qwen. Simplify the paths first.')
    requested=budget//MIB-576
    cap=min(requested,max(4096,state['available_mib']-1024))
    cache=min(3072,max(640,cap-3500))
    ctx=8192 if len(prompt)<3500 else 16384 if len(prompt)<10000 else 32768
    port=ephemeral_port()
    base=f'http://127.0.0.1:{port}'
    cmd=[sys.executable,'-B',str(ROOT/'tools/run.py'),'--port',str(port),'--ctx',str(ctx),
         '--memory-mib',str(cap),'--cache-mib',str(cache),'--stats','--dflash2']
    progress(.31,'Loading the guarded Qwen4 SVG worker')
    t=time.monotonic()
    log=folder/'qwen.log'
    with log.open('x') as stream:
        proc=subprocess.Popen(cmd,stdout=stream,stderr=stream)
        try:
            wait_for_server(proc,base,log)
            loaded=time.monotonic()
            progress(.42,'Generating editable SVG with Qwen4')
            payload=dict(model=MODEL_ID,temperature=0,seed=42,reasoning_effort='none',
                         messages=[dict(role='user',content=prompt)],max_tokens=-1)
            try:
                reply=call(base+'/v1/chat/completions',payload,timeout=14400)
            except urllib.error.HTTPError as exc:
                with exc:
                    if exc.code in (400,413):
                        raise ValueError('The native model rejected the SVG prompt. Simplify the source or shorten the instructions.') from None
                    raise RuntimeError(f'Native Qwen HTTP {exc.code}') from None
            if reply.get('model')!=MODEL_ID or len(reply['choices'])!=1:
                raise ValueError('Unexpected Qwen model or response')
            choice=reply['choices'][0]
            if choice['finish_reason']!='stop':
                raise ValueError('Incomplete SVG. Reduce source complexity or request a simpler design.')
            finished=time.monotonic()
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    counters=snapshot(log)[-1]
    stats={k:v for k,v in counters.items() if isinstance(v,(int,float))}
    return choice['message']['content'],dict(model=MODEL_ID,context=ctx,process_mib=cap,expert_cache_mib=cache,
        load_s=loaded-t,generation_s=finished-loaded,unload_s=time.monotonic()-finished,
        usage=reply.get('usage'),timings=reply.get('timings'),counters=stats)


def rejected_svg(folder,inference,text,exc):
    """Record bounded evidence without persisting source, raw output or arbitrary keys."""
    fields={
        'inference': ('context','prompt_tokens','generated_tokens','load_s','ttft_s','elapsed_s',
                      'generation_s','unload_s','hot_layers','layer_cache_hits','layer_evictions',
                      'retained_layer_bytes','tied_projection_and_norm_bytes','kv_bytes','mlx_peak_bytes'),
        'usage': ('prompt_tokens','completion_tokens','total_tokens'),
        'timings': ('predicted_n','predicted_ms','predicted_per_second','prompt_ms','prompt_per_second',
                    'draft_n','draft_n_accepted'),
        'stream': ('logical_bytes','read_spans','read_s','foreground_wait_s','blocks','prefetched_blocks'),
        'counters': ('requests','ready_hits','inflight_hits','expert_bytes_issued','engram_bytes',
                     'peak_metal_allocated_bytes','process_read_bytes','route_wait_s','evictions'),
    }
    code='invalid SVG'
    for marker,description in (
        ('attribute or value','unsupported attribute'),('element or nesting','unsupported element'),
        ('path','invalid path'),('unsafe SVG XML','malformed or unsafe XML'),
        ('gradient','invalid geometry or gradient'),('allocation','rendering limit'),
        ('color','invalid color'),('size','parser limit')):
        if marker in str(exc):
            code=description
            break
    data=dict(reason=code,answer_chars=len(text) if isinstance(text,str) else 0,
              model='qwen4' if inference.get('model')==MODEL_ID else 'nexora-vector-4bit')
    for group,keys in fields.items():
        src=inference if group=='inference' else inference.get(group)
        if isinstance(src,dict):
            data[group]={key:src[key] for key in keys
                         if type(src.get(key)) in (int,float) and abs(src[key])<1e30 and math.isfinite(src[key])}
    encoded=json.dumps(data,separators=(',',':'),allow_nan=False)
    if len(encoded)<=4096:
        (folder/'failure.json').write_text(encoded)
    return code


def vectors(kind,p,folder,budget,progress):
    import media_svg as svg
    progress(.04,'Checking the source')
    stats={}
    source=None
    output=None
    if kind=='vectorize':
        raw=p.pop('image')
        data=re.fullmatch(r'data:image/(?:png|jpeg|webp|bmp|x-ms-bmp);base64,([A-Za-z0-9+/=]+)',raw)
        if not data:
            raise ValueError('Expected an image data URL with PNG, JPEG, WebP or BMP bytes.')
        raster=base64.b64decode(data[1],validate=True)
        del data,raw
        if p.get('model')==ANIONEX_ID:
            from media_anionex import vectorize
            source,stats['inference']=vectorize(raster,folder,budget,progress)
            stats['tracer']=ANIONEX_ID
            output=source
        else:
            p=svg.trace_options(p)
            progress(.13,'Tracing geometry and colors')
            start=time.monotonic()
            source=svg.vectorize(raster,p)
            stats.update(tracer='vtracer',trace_s=time.monotonic()-start)
            if not p.get('prompt'):
                output=source
        del raster
        gc.collect()
    elif kind in ('preview','edit'):
        source=svg.validate(p['svg'])
        if kind=='preview':
            output=source
    if source is not None and output is None:
        output=svg.edit(source,p)
    if output is None:
        if p.get('model')=='nexora-vector-4bit':
            from media_download import NEXORA,NEXORA_MANIFEST,check_install
            from media_nexora import generate
            check_install(NEXORA,NEXORA_MANIFEST)
            text,stats['inference']=generate(svg.prompt(p,source),NEXORA,budget,progress)
        else:
            text,stats['inference']=qwen(svg.prompt(p,source),folder,budget,progress)
        try:
            output=svg.extract(text)
        except (ValueError,OverflowError) as exc:
            reason=rejected_svg(folder,stats['inference'],text,exc)
            raise ValueError(f'Model SVG rejected ({reason}). Request simpler static shapes and inline fills.') from None
        del text
    progress(.89,'Validating static vector geometry')
    source=svg.finalize(output,p)
    png=svg.preview(source)
    root=ET.fromstring(source)
    tags=[e.tag.split('}')[-1] for e in root.iter()]
    stats.update(width=root.get('width'),height=root.get('height'),groups=tags.count('g'),
                 paths=tags.count('path'),shapes=sum(k in svg.SHAPES for k in tags),
                 svg_bytes=len(source.encode()),png_bytes=len(png))
    (folder/'art.svg').write_text(source)
    (folder/'art.png').write_bytes(png)
    return stats


def work(kind,p,folder,budget,progress,control):
    if kind=='video':
        from media_download import MODEL
        import media_wan
        result=media_wan.generate(p,MODEL,folder,budget,progress,resident_control=control)
        if p.get('export_frames'):
            with zipfile.ZipFile(folder/'frames.zip','x') as archive:
                for frame in sorted((folder/'frames').glob('*.png')):
                    archive.write(frame,arcname=frame.name)
            shutil.rmtree(folder/'frames')
        return result
    return vectors(kind,p,folder,budget,progress)


def main(handle=work):
    kind,path,limit,owner,*options=sys.argv[1:]
    if os.getpgrp()!=os.getpid() or os.getppid()!=int(owner):
        raise SystemExit('Private supervised worker required')
    threading.Thread(target=watch_parent,args=(int(owner),),daemon=True).start()
    folder=Path(path)
    def report(fraction,message):
        f=folder/'progress.tmp'
        f.write_text(json.dumps(dict(fraction=float(fraction),message=message)))
        f.replace(folder/'progress.json')
    try:
        p=json.loads((folder/'request.json').read_text())
        result=handle(kind,p,folder,int(limit),report,'--resident-control' in options)
        (folder/'metadata.json').write_text(json.dumps(result,allow_nan=False))
    except Exception as e:
        (folder/'error.txt').write_text(str(e)[:800] or type(e).__name__)
        raise

if __name__=='__main__':
    main()
