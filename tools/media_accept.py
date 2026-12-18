"""Local integration checks against a dedicated running Studio. Saves generated artifacts."""
import argparse
import base64
import json
from pathlib import Path
import time
import urllib.request
import urllib.error

from media_guard import host
from run import MODEL_ID


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8080)
    parser.add_argument('--source',type=Path,required=True,help='reference PNG')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--chat',help='exercise this coding model first')
    parser.add_argument('--wait',type=int,default=0,help='seconds to wait for coding worker headroom')
    parser.add_argument('--edit',action='store_true',help='request an additional semantic edit')
    parser.add_argument('--video',action='store_true',help='generate a short video')
    args=parser.parse_args()
    args.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(path,p=None,headers=None,raw=False):
        req=urllib.request.Request(f'http://127.0.0.1:{args.port}'+path,
            data=None if p is None else json.dumps(p).encode(),
            headers=headers or {'Content-Type':'application/json'})
        with opener.open(req,timeout=900) as response:
            return response.read() if raw else json.load(response)
    def save(name,item):
        (args.out/(name+'.json')).write_text(json.dumps(item,indent=2))
        if 'elapsed_s' in item:
            print(name,item['status'],item['elapsed_s'],item.get('error'),flush=True)
    def submit(endpoint,**kwargs):
        return request('/v1/'+endpoint,dict(profile='low',**kwargs))['id']
    def finish(name,key,expected='completed',cancel=False):
        route='/v1/jobs/'+key
        last=None
        while True:
            row=request(route)
            if row['status'] in ('completed','failed','cancelled'):
                break
            if row['message']!=last:
                print(name,row['message'],flush=True)
                last=row['message']
            if cancel and row['progress']>=.42:
                request(route+'/cancel',{})
                cancel=False
            time.sleep(.15)
        save(name,row)
        if row['status']!=expected:
            raise RuntimeError(f"Expected {expected}, got {row['status']}: {row['error']}")
        for fmt,path in row['files'].items():
            data=request(path,raw=True)
            assert data and request(path,headers={'Range':'bytes=0-7'},raw=True)==data[:8]
            (args.out/(name+'.'+('zip' if fmt=='frames' else fmt))).write_bytes(data)
        if not row['files']:
            try:
                request(route+'/result',raw=True)
            except urllib.error.HTTPError as exc:
                if exc.code!=409:
                    raise
            else:
                raise AssertionError('Unpublished output available')
        return row
    save('models',request('/v1/models'))
    if args.chat:
        from run_peer import launch_floor
        ctx=request('/status')['contexts'][args.chat]
        needed=launch_floor(argparse.Namespace(ctx=ctx,model='qwen4' if args.chat==MODEL_ID else 'inkling',
                                               inkling_trial_sha256=None))
        deadline=time.monotonic()+args.wait
        while args.wait:
            s=host()
            if s['pressure']==1 and s['available_mib']>=needed+150:
                break
            if time.monotonic()>=deadline:
                raise MemoryError(f'Not enough quiet headroom for coding worker ({needed} MiB plus margin)')
            time.sleep(5)
        chat=request('/v1/chat/completions',dict(model=args.chat,max_tokens=32,temperature=0,
             messages=[dict(role='user',content='Return exactly the word READY')]))
        save('chat',chat)
        active=request('/status')
        save('active',active)
        assert active['active_model']==args.chat
    image='data:image/png;base64,'+base64.b64encode(args.source.read_bytes()).decode()
    finish('trace',submit('svg/vectorize',image=image))
    idle=request('/status')
    save('idle',idle)
    assert idle['active_model'] is None
    finish('mono',submit('svg/vectorize',image=image,prompt='Convert this icon into a monochrome design'))
    if args.video:
        key=submit('videos/generations',prompt='An orange sailboat gliding across a turquoise lake in bright sunlight.',
                   width=320,height=192,frames=5,steps=3,fps=8,seed=42,export_frames=True,stream_projections=True)
        finish('clip',key)
    else:
        if host()['available_mib']<4608:
            raise MemoryError('Need 4608 MiB for live cancellation test')
        key=submit('svg/generations',model=MODEL_ID,prompt='Draw a colorful city scene with tall buildings.')
        queued=submit('svg/vectorize',image=image)
        request('/v1/jobs/'+queued+'/cancel',{})
        finish('queued',queued,'cancelled')
        stopped=finish('interrupt',key,'cancelled',True)
        assert stopped['metadata']['monitor']['process_group_released']
    finish('unsafe',submit('svg/preview',svg='<svg><script>alert(1)</script></svg>'),'failed')
    finish('recovery',submit('svg/preview',svg=(args.out/'trace.svg').read_text()))
    assert (args.out/'trace.png').read_bytes()==(args.out/'recovery.png').read_bytes()
    if args.edit:
        finish('gulls',submit('svg/edits',svg=args.source.with_suffix('.svg').read_text(),
               prompt='Keep all existing artwork exactly. Add a group named gulls with two small dark teal flying birds drawn as curved strokes in the sky, above the sun.'))
    print('Passed local integration checks')

if __name__=='__main__':
    main()
