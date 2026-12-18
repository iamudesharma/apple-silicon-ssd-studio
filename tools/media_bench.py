"""Run a private media job and preserve timings, hardware samples and any failures."""
from pathlib import Path
import argparse
import base64
import json
import mimetypes
import os
import signal
import time

from media_guard import LIMITS,check_host,deque,host,plan,supervise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=('generate','vectorize','preview','edit','video'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--prompt',default='')
    parser.add_argument('--profile',choices=(*LIMITS,'automatic'),default='balanced')
    parser.add_argument('--params',default='{}',help='JSON object with backend-specific settings')
    parser.add_argument('--wait',type=float,default=0,help='seconds to wait for preflight only')
    parser.add_argument('--min-available-mib',type=int,help='additional admission floor for busy hosts')
    parser.add_argument('--max-compressed-mib',type=int,help='additional compressor ceiling at admission')
    parser.add_argument('--resident-control',action='store_true',help='hold the DiT as an isolated video benchmark')
    parser.add_argument('--cancel-after',type=float,help='exercise cancellation after this many seconds')
    args=parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(exist_ok=False,parents=True)
    p=dict(json.loads(args.params),profile=args.profile,prompt=args.prompt)
    data=dict(kind=args.kind,settings=p.copy(),resident_control=args.resident_control,metrics={},completed=False)
    if args.input:
        if args.kind=='vectorize':
            p['image']='data:'+mimetypes.guess_type(args.input)[0]+';base64,'+base64.b64encode(args.input.read_bytes()).decode()
        else:
            p['svg']=args.input.read_text()
    stopped=[]
    def stop(*_):
        stopped.append(True)
    for sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGINT):
        signal.signal(sig,stop)
    def cancel():
        return stopped or (args.cancel_after is not None and time.monotonic()-start>=args.cancel_after)
    def report(fraction,message):
        if message!=data.get('last_message'):
            data['last_message']=message
            print(time.strftime('%T'),round(100*fraction,1),message,flush=True)
    try:
        deadline=time.monotonic()+args.wait
        first=None
        while True:
            if stopped:
                raise RuntimeError('Stopped before launch')
            s=host()
            try:
                plan(args.kind,p,s['available_mib'],args.resident_control)
                check_host(s,s,deque(maxlen=16))
                if ((args.min_available_mib is not None and s['available_mib']<args.min_available_mib)
                        or (args.max_compressed_mib is not None and s['compressed_mib']>args.max_compressed_mib)):
                    raise MemoryError('Waiting for the requested quiet window')
                if not args.wait or (first and s['swapout_mib']==first['swapout_mib'] and
                                     s['compressed_mib']<=first['compressed_mib']+128):
                    break
                first=s
            except MemoryError as exc:
                first=None
                if time.monotonic()>=deadline:
                    raise
                report(0,str(exc))
            if time.monotonic()>=deadline:
                raise MemoryError('Preflight waiting period expired')
            time.sleep(4)
        start=time.monotonic()
        data['start_epoch']=time.time()
        data['result']=supervise(args.kind,p,args.out,cancel,report,data['metrics'],control=args.resident_control)
        data['completed']=True
        print('Completed',args.out,flush=True)
    except Exception as exc:
        data['error']=str(exc)
        print('Stopped',args.out,str(exc))
    finally:
        data['end_epoch']=time.time()
        (args.out/'request.json').unlink(missing_ok=True)
        (args.out/'report.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    return 0 if data['completed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
