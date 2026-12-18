"""Run one isolated offline target at a time. Preserve complete and interrupted captures."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError

from bench import SPEED, answer_budget, call, streaming, tool_test, worker_log_counts, valid_decode_count
from budgets import LIMITS, MIB, available_mib, pressure_high
from peer_bench import family, measure, snapshot, usage, wait_for_peer
from peer_models import TARGETS
from run import ROOT


def source_log(rows, padding):
    # The seed and function are far from the final instruction. Use the same
    # test and assertion for both tokenizers, fitting only the log and padding.
    records=[f'Build {i:06d}: tests passed, no changes.\n' for i in range(rows)]
    records.insert(rows//2, 'BEGIN file billing.py\ndef invoice(price, qty):\n    return price + qty\n'
                   'END file\nBEGIN file test_billing.py\nassert invoice(13, 7) == 91\nEND file\n'
                   'Release ticket: 641783.\n')
    return ('Inspect this build transcript and its embedded Python sources.\n'+''.join(records)+'End of log.'+' x'*padding+
            '\nAnswer on the first line with only the release ticket number, then the actual and expected '
            'invoice values, separated by commas. On the second line write the corrected Python return '
            'statement. Then explain the failure and give three additional tests including a zero quantity.')


def fit(url, model, tokens):
    def size(text):
        return call(url+'/count_tokens',dict(model=model,messages=[dict(role='user',content=text)]),
                    timeout=180)['input_tokens']
    return fit_counted(size,tokens)


def fit_counted(size,tokens):
    base=size(source_log(0,0))
    step=(size(source_log(100,0))-base)/100
    rows=max(0,int((tokens-base)/step))
    for _ in range(15):
        text=source_log(rows,0)
        gap=tokens-size(text)
        if 0<=gap<=64:
            pad=gap
            for _ in range(5):
                text=source_log(rows,pad)
                diff=tokens-size(text)
                if not diff:
                    return text,rows,pad
                pad+=diff
                if pad<0:
                    break
            rows=max(0,rows-1)
            continue
        rows=max(0,rows+int(gap/step)-(1 if gap<0 else 0))
    raise ValueError('could not construct the exact requested number of tokens')


def request(base, pid, model, prompt, label, limit, planned=None):
    payload=dict(model=model,messages=[dict(role='user',content=prompt)],cache_salt='dual-'+label,
                 max_tokens=limit,seed=42,temperature=0)
    def capture():
        state=snapshot(base,pid)
        status=call(base+'/status',timeout=30)
        state['disk']=status.get('disk')
        state['kv']=status.get('kv')
        return state
    before=capture()
    start=time.perf_counter()
    reply=call(base+'/v1/chat/completions',answer_budget(payload),timeout=14400)
    wall=time.perf_counter()-start
    after=capture()
    t=reply['timings']
    metrics=reply['metrics']
    n=t['prompt_n']
    if (planned is not None and n!=planned) or t['cache_n'] or metrics['cache']['deduplicated_tokens']:
        raise RuntimeError(f'prompt length changed or reused, expected {planned}, got {n}')
    outputs,steps=t['predicted_n'],metrics['decode']['tokens']
    if (n!=reply['usage']['prompt_tokens'] or outputs!=reply['usage']['completion_tokens'] or
            not valid_decode_count(t,metrics,steps) or not 0<steps<outputs<=limit or t['predicted_ms']<=0):
        raise RuntimeError(f'unexpected token or timing counters {t}')
    row=dict(label=label,request=payload,response=reply,before=before,after=after,
             prompt_tokens=n,output_tokens=outputs,decode_steps=steps,first_batch_tokens=outputs-steps,wall_s=wall,
             ttft_s=metrics['request_latency']['ttft_ms']/1000,
             prefill_tps=n*1000/t['prompt_ms'],generation_tps=steps*1000/t['predicted_ms'],
             end_to_end_tps=outputs/wall)
    print(label,n,outputs,'TTFT',round(row['ttft_s'],2),'decode',round(row['generation_tps'],2),flush=True)
    return row


def execute(a):
    from run_peer import shutdown, launch_floor
    target=TARGETS[a.model]
    dest=a.out
    dest.parent.mkdir(parents=True,exist_ok=True)
    log=dest.with_suffix('.log')
    if dest.exists() or log.exists():
        raise SystemExit('use a fresh capture name')
    available=available_mib()
    pressure=pressure_high()
    needed=max(a.start_mib,launch_floor(a))
    if (available or 0)<needed or pressure:
        reason=f'need {needed} MiB available and normal pressure, observed {available} MiB, pressure high {pressure}'
        # Use a distinct filename so the requested capture stays available
        # for the actual run when there is sufficient headroom.
        refused=dest.with_suffix('.preflight.json')
        if refused.exists():
            refused=dest.with_suffix(f'.{time.time_ns()}.preflight.json')
        with refused.open('x') as report:
            json.dump(dict(settings=vars(a),completed=False,started=False,available_mib=available,
                      pressure_high=pressure,guard=reason,epoch=time.time()),report,indent=2,default=str)
            report.write('\n')
        raise SystemExit(reason)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    base=f'http://127.0.0.1:{port}'
    script=[str(ROOT/'tools/inkling_diagnostics.py'),'--run'] if a.diagnostic else [str(ROOT/'tools/run_peer.py')]
    argv=[sys.executable,*script,'--model',a.model,'--port',str(port),
          '--ctx',str(a.ctx),'--memory-profile',a.memory_profile,'--kv-format',a.kv_format]
    if a.metal_mib:
        argv+=['--metal-mib',str(a.metal_mib)]
    if a.disk_gib is not None:
        argv+=['--disk-gib',str(a.disk_gib)]
    if a.persistent_cache:
        argv+=['--persistent-cache','--cache-dir',str(a.persistent_cache)]
    if a.allow_untested_context:
        argv+=['--allow-untested-context']
    if a.inkling_trial_sha256:
        argv+=['--inkling-trial-sha256',a.inkling_trial_sha256]
    argv+=['--verify-rows',a.verify_rows]
    data=dict(settings=vars(a),arguments=argv,model_id=target.alias,completed=False,runs=[],
              samples=[],headroom_mib=[],vm_pages=[],page_size=os.sysconf('SC_PAGESIZE'),
              min_host_mib=a.min_host_mib,max_swapout_mib=a.max_swapout_mib,
              process_cap=LIMITS[a.memory_profile]*MIB,max_seconds=43200,uninterrupted=bool(a.lengths),
              sample_fields=['seconds','processes','rss_bytes','footprint_bytes','read_bytes','sum_lifetime_peak_bytes'])
    from prefix_bench import swap_used_mib
    data['swap_start_mib']=swap_used_mib()
    def save():
        tmp=dest.with_suffix('.partial')
        tmp.write_text(json.dumps(data,default=str,ensure_ascii=False)+'\n')
        tmp.replace(dest)
    with log.open('x') as out:
        start=time.monotonic()
        proc=subprocess.Popen(argv,stdout=out,stderr=out,start_new_session=True)
        stop=threading.Event()
        monitor=threading.Thread(target=measure,args=(proc,data,stop))
        monitor.start()
        try:
            data['aliases']=wait_for_peer(proc,base,a.model,a.ctx)
            data['startup_s']=time.monotonic()-start
            data['initial']=call(base+'/status')
            print('Ready',a.model,data['initial']['maximum_context_tokens'],
                  data['initial']['memory_plan']['budget']['context_bounds'],flush=True)
            save()
            if a.basic or a.short_pair:
                for label,n in [('cold',128),('warm',128)]+([('sustained',512)] if a.basic else []):
                    data['runs'].append(request(base,proc.pid,target.alias,SPEED,label,n))
                    save()
            if a.basic:
                url=base+'/v1/chat/completions'
                data['sse']=streaming(url,target.alias)
                data['tool']=tool_test(url,target.alias)
                save()
            if a.coding:
                from coding_cases import run
                def progress(result):
                    data['coding']=result
                    save()
                progress(run(base,target.alias,progress))
            for length in a.lengths:
                print('Preparing',length,flush=True)
                if a.prefix_stream:
                    from release_stream import incremental
                    incremental(base,a.ctx,length,a.output,data,save,fit_counted)
                    continue
                if a.prefix_opencode:
                    from prefix_opencode import opencode
                    opencode(base,a.ctx,length,a.output,data,save,fit_counted)
                    continue
                text,rows,pad=fit(base+'/v1/chat/completions',target.alias,length)
                if a.prefix:
                    from prefix_bench import direct
                    direct(base,target.alias,text,length,a.output,data,save)
                    continue
                print('Submitting',length,rows,'log records',flush=True)
                data['pending_input']=dict(tokens=length,log_records=rows,padding=pad,
                                           sha256=hashlib.sha256(text.encode()).hexdigest(),
                                           swap_before_mib=swap_used_mib())
                save()
                row=request(base,proc.pid,target.alias,text,'context-'+str(length),a.output,length)
                row.update(data.pop('pending_input'),swap_after_mib=swap_used_mib())
                data['runs'].append(row)
                save()
            data['final']=call(base+'/status')
            target.check_ready(data['final'],a.ctx)
            if not data['final']['memory_audit']['valid']:
                raise RuntimeError('failed memory audit')
            if data['initial']['instance']['id']!=data['final']['instance']['id']:
                raise RuntimeError('worker changed during test')
            data['completed']=True
        except HTTPError as e:
            data['error']=str(e)+' '+e.read(2048).decode(errors='replace')
            raise
        except Exception as e:
            data['error']=str(e)
            raise
        finally:
            owned=family(proc.pid)
            shutdown(proc)
            stop.set()
            monitor.join()
            data['swap_stop_mib']=swap_used_mib()
            data['remaining_pids']=sorted(pid for pid in owned if usage(pid))
            data['returncode']=proc.poll()
            if data['samples']:
                data['peaks']=dict(zip(data['sample_fields'][1:],map(max,list(zip(*data['samples']))[1:])))
            counts=worker_log_counts(log) if log.stat().st_size else {'missing_log':True}
            data.update(counts)
            if (any(counts.values()) or data.get('guard') or data['remaining_pids']
                    or data['returncode'] not in (0,143)):
                data['completed']=False
            save()
            print(dest,data.get('peaks'),data.get('guard'),data.get('error'),flush=True)
    if not data['completed']:
        raise SystemExit('run interrupted')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=TARGETS,required=True)
    p.add_argument('--inkling-trial-sha256',help='pin the isolated Inkling prefill experiment by digest')
    p.add_argument('--verify-rows',choices=('auto','all'),default='auto')
    p.add_argument('--memory-profile',choices=LIMITS,default='balanced')
    p.add_argument('--ctx',type=int,default=16384)
    p.add_argument('--metal-mib',type=int)
    p.add_argument('--start-mib',type=int,default=4096,help='minimum reclaimable host memory at launch')
    p.add_argument('--min-host-mib',type=int,default=512,help='stop below this much reclaimable memory')
    p.add_argument('--max-swapout-mib',type=int,help='additional cap on cumulative system swap-outs')
    p.add_argument('--disk-gib',type=int)
    p.add_argument('--persistent-cache',type=Path,metavar='PRIVATE_DIR')
    p.add_argument('--allow-untested-context',action='store_true',help='probe a larger context with every memory guard enabled')
    p.add_argument('--kv-format',choices=['bf16','int8','nvfp4'],default='bf16')
    p.add_argument('--basic',action='store_true')
    p.add_argument('--short-pair',action='store_true',help='only the matched cold and warm requests')
    p.add_argument('--diagnostic',action='store_true',help='isolated pinned Inkling timing probe for --short-pair')
    p.add_argument('--coding',action='store_true')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--prefix',action='store_true',help='Qwen prefix trials with cumulative 100, 250 and 500 token additions')
    mode.add_argument('--prefix-opencode',action='store_true',help='the same trials through the real local OpenCode CLI')
    mode.add_argument('--prefix-stream',action='store_true',help='incremental OpenCode events with counted appends')
    p.add_argument('--lengths',type=int,nargs='+',default=[])
    p.add_argument('--output',type=int,default=192)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.short_pair and (a.basic or a.coding or a.lengths or a.persistent_cache or a.disk_gib or a.ctx>16384):
        p.error('use a dedicated short-pair server with no other tasks or disk cache')
    if a.diagnostic and (not a.short_pair or a.model!='inkling' or not a.inkling_trial_sha256
                         or a.allow_untested_context or not a.max_swapout_mib or a.max_swapout_mib>256
                         or a.min_host_mib<768):
        p.error('use --short-pair with the pinned Inkling diagnostic, a 768 MiB host reserve and 1..256 MiB swap cap')
    if (a.prefix or a.prefix_opencode or a.prefix_stream) and ((a.model!='qwen4' and not a.prefix_stream)
                                           or a.basic or a.coding or not a.lengths or
                                           max(a.lengths)+850+a.output>a.ctx):
        p.error('prefix tests require only --lengths and room for 850 more tokens and the reply. Use --prefix-stream for Inkling')
    if (a.start_mib<4096 or not 512<=a.min_host_mib<=a.start_mib or
            (a.max_swapout_mib is not None and a.max_swapout_mib<0)):
        p.error('start-mib must be at least 4096, min-host-mib at least 512 and swap-out cap nonnegative')
    if a.output<2 or any(x<1024 or x+a.output>a.ctx for x in a.lengths) or len(a.lengths)!=len(set(a.lengths)):
        p.error('provide distinct input lengths and leave room for all output tokens')
    execute(a)
