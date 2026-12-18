"""Run a separately staged, pinned qwen4m1 build on the original split GGUF."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import socket
import subprocess
import re
import sys
import threading
import time

from bench import CASES, WORKLOADS, call, streaming, tool_test, worker_log_counts
from budgets import available_mib, reclaimable_mib, PROFILES
from run import ROOT, MODEL_ID
from peer_models import TARGETS

# The release's Unsloth name is a shortcut that enables a 128-place
# staging arena. Use a local label with the exact same --model-dir instead.
ID='local/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS'
STAGING_BYTES=293601280
LIB=ct.CDLL('/usr/lib/libproc.dylib')


def usage(pid, with_cpu=False):
    # proc_pid_rusage(RUSAGE_INFO_V4) starts with uuid[16] then uint64 fields.
    data=(ct.c_uint64*64)()
    if LIB.proc_pid_rusage(pid,4,ct.byref(data))!=0:
        return ()
    result=(data[8],data[9],data[18],data[30])
    if with_cpu:
        # ri_user_time and ri_system_time use the hardware timebase on arm64.
        ratio=(ct.c_uint32*2)()
        if ct.CDLL(None).mach_timebase_info(ct.byref(ratio)) or not ratio[1]:
            raise RuntimeError('could not determine Mach timebase')
        return (*result,(data[2]+data[3])*ratio[0]//ratio[1])
    return result


def family(pid):
    todo=[pid]
    found=set()
    while todo:
        current=todo.pop()
        if current in found:
            continue
        found.add(current)
        children=(ct.c_int*128)()
        n=LIB.proc_listchildpids(current,children,ct.sizeof(children))
        if n>0:
            todo.extend(c for c in children if c>0)
    return found


def measure(proc, result, stop):
    # Exceptions on a background thread must stop the benchmark, too.
    try:
        _measure(proc, result, stop)
    except Exception as error:
        result['guard']=f'monitor failure {error!r}'
        proc.terminate()


def _measure(proc, result, stop):
    start=time.monotonic()
    epoch=time.time()
    result['monitor_epoch']=epoch
    previous=start
    deadline=start+(result.get('max_seconds') or (7200 if result.get('context_lengths') else 900))
    sample=result['samples']
    last=0
    while proc.poll() is None and not stop.is_set():
        now=time.monotonic()
        if result.get('uninterrupted'):
            gap=now-previous
            skew=abs((time.time()-epoch)-(now-start))
            if gap>5 or skew>2:
                result.update(guard='interrupted measurement or clock discontinuity',
                              gap_s=gap,wall_clock_difference_s=skew)
                proc.terminate()
                return
        previous=now
        values=[r for pid in family(proc.pid) if (r:=usage(pid))]
        if values:
            rss,footprint,read,peak=map(sum,zip(*values))
            sample.append([round(now-start,3),len(values),rss,footprint,read,peak])
            limit=result.get('process_cap',10_000_000_000)
            if max(peak,rss,footprint)>limit:
                result['guard']=f'{limit} bytes combined process cap'
        if now-last>=1:
            last=now
            try:
                report=subprocess.check_output(['/usr/bin/vm_stat'], text=True, timeout=3, env={'LC_ALL':'C'})
            except (OSError,subprocess.SubprocessError):
                report=''
            headroom=reclaimable_mib(report)
            result['vm_pages'].append({k:int(v) for k,v in re.findall(
                r'^(Swapouts|Swapins|Pages wired down|Pages occupied by compressor):\s*(\d+)',report,re.M)})
            result['headroom_mib'].append(headroom)
            floor=result.get('min_host_mib',512)
            if headroom is None or headroom<floor:
                result['guard']=f'less than {floor} MiB host headroom'
            history=result['vm_pages']
            if result.get('max_swapout_mib') is not None:
                first=history[0].get('Swapouts')
                current=history[-1].get('Swapouts')
                if first is None or current is None or current<first:
                    result['guard']='host swap counters unavailable'
                elif (current-first)*os.sysconf('SC_PAGESIZE')>result['max_swapout_mib']*2**20:
                    result['guard']='cumulative host swap-out limit'
            if len(history)>=16:
                outs=[s.get('Swapouts') for s in history[-16::5]]
                if None in outs:
                    result['guard']='host swap counters unavailable'
                elif all(x<y for x,y in zip(outs,outs[1:])) and (outs[-1]-outs[0])*os.sysconf('SC_PAGESIZE')>=128*2**20:
                    result['guard']='sustained host swap-outs'
        if now>deadline or (not values and now-start>1):
            result['guard']='time or measurement limit'
        if 'guard' in result:
            proc.terminate()
            return
        stop.wait(.10)


def snapshot(base, pid):
    r=call(base+'/status',timeout=6)
    state={key:r[key] for key in ('streamed_experts','streamed_table','memory_actual','model_timing',
                                  'thermal_state','memory_pressure','metrics','verify_rows')}
    counters={k:v for k in family(pid) if (v:=usage(k,with_cpu=True))}
    state['process_disk_bytes']={k:v[2] for k,v in counters.items()}
    state['process_cpu_ns']={k:v[4] for k,v in counters.items()}
    return state


def prompts(url, result):
    if result['context_lengths']:
        from context_bench import long_prompt, source_prompt
        def count(payload):
            return call(url+'/count_tokens',dict(model=MODEL_ID,messages=payload['messages']))['input_tokens']
        limit,build=(256,source_prompt) if result.get('source_review') else (16,long_prompt)
        for n in result['context_lengths']:
            length=min(n,result['ctx']-limit)
            prompt=build(length,limit,count)['messages'][0]['content']
            yield f'context_{n}',prompt,limit,length
    else:
        for label, prompt, n in WORKLOADS:
            yield label,prompt,n,None
            if not result['suite']:
                break


def suite(base, result, save, pid):
    url=base+'/v1/chat/completions'
    result['runs']=[]
    for label,prompt,n,planned in prompts(url,result):
        payload=dict(model=MODEL_ID,temperature=0,seed=42,max_tokens=n,cache_salt=f'peer-{label}',
                     messages=[dict(role='user',content=prompt)])
        before=snapshot(base,pid)
        start=time.monotonic()
        response=call(url,payload,timeout=3600 if planned else 240)
        wall=time.monotonic()-start
        after=snapshot(base,pid)
        timing=response['timings']
        metrics=response['metrics']
        if timing['cache_n'] or metrics['cache']['deduplicated_tokens']:
            raise RuntimeError('unexpected cache reuse')
        speed=dict(prompt_tokens=metrics['prefill']['tokens'],decode_steps=metrics['decode']['tokens'],
                   prompt_tps=timing['prompt_per_second'],generation_tps=timing['predicted_per_second'])
        row=dict(label=label,payload=payload,response=response,wall_s=wall,speed=speed,
                 before=before,after=after)
        a,b=before['process_cpu_ns'],after['process_cpu_ns']
        if a and a.keys()==b.keys():
            row['cpu_pct']=(sum(b.values())-sum(a.values()))/wall/1e7
        result['runs'].append(row)
        if planned:
            from context_bench import CODE, POLICY_NUMBERS
            answer=response['choices'][0]['message']['content'].strip()
            expected=CODE
            if result.get('source_review'):
                expected=POLICY_NUMBERS
                answer=answer.partition('\n')[0].replace(' ','')
            row.update(planned_tokens=planned, expected=expected, exact_retrieval=answer==expected)
            if speed['prompt_tokens']!=planned:
                raise RuntimeError('token count differs from requested context size')
        if label=='cold':
            result.update(payload=payload,response=response,wall_s=wall,speed=row['speed'])
        print(label,row['speed'],timing.get('cache_n'),flush=True)
        save()
    if not result['suite']:
        return
    result['answers']=[]
    for prompt,expected in CASES+json.loads((ROOT/'tests/extended.json').read_text()):
        answer=call(url,dict(model=MODEL_ID,temperature=0,seed=42,max_tokens=16,
                            messages=[dict(role='user',content=prompt)]))
        content=answer['choices'][0]['message'].get('content') or ''
        result['answers'].append(dict(prompt=prompt,expected=expected,actual=content,
                                      passed=content.strip().casefold()==expected.casefold()))
        save()
    result['exact_matches']=sum(x['passed'] for x in result['answers'])
    result['sse_output']=streaming(url)
    result['tool_call']=tool_test(url)


def wait_for_peer(proc, base, model='qwen4',ctx=None):
    deadline=time.monotonic()+300
    while proc.poll() is None and time.monotonic()<deadline:
        try:
            state=call(base+'/status',timeout=2)
            if state.get('ready') and state['instance']['pid'] in family(proc.pid):
                target=TARGETS[model]
                target.check_ready(state,ctx)
                models=call(base+'/v1/models')
                ids=[x['id'] for x in models['data']]
                if target.alias not in ids:
                    raise RuntimeError('missing OpenCode alias')
                return ids
        except OSError:
            pass
        time.sleep(.5)
    raise RuntimeError('external server exited at startup or timed out')


def workflows(base, result, save, log, pid):
    """Reuse the native API fixtures against the upstream server."""
    from context_bench import PRACTICAL, practical, stream
    url=base+'/v1/chat/completions'
    result.update(runs=[],checks={})

    def send(name,payload,cancel=False):
        # This server selects reusable prefixes by salt. Isolate unrelated
        # fixtures while preserving the history across the two turns.
        payload=dict(payload,cache_salt='api-'+case)
        payload.pop('cache_prompt',None)
        row=dict(name=name,payload=payload)
        result['runs'].append(row)
        start=time.perf_counter()
        if payload.get('stream'):
            row.update(stream(url,payload,120,start,cancel))
        else:
            response=call(url,payload,timeout=120)
            choice=response['choices'][0]
            row.update(message=choice['message'],finish_reason=choice['finish_reason'],
                       usage=response['usage'],timings=response['timings'],
                       input_tokens=response['usage']['prompt_tokens'])
        row['wall_s']=time.perf_counter()-start
        if not cancel:
            row['output']=row['message'].get('content') or ''
        save()
        return row

    for case in PRACTICAL:
        checks=practical(case,send,result['ctx'],log,cancel_marker=b'Cancelled')
        result['checks'][case]=checks
        print(case,checks,flush=True)
        save()
    # Exercise the launcher's idle pressure path without inducing host pressure.
    from run_peer import release
    from context_bench import chat, user
    def allocation():
        state=call(base+'/status',timeout=6)
        values=[r for member in family(pid) if (r:=usage(member))]
        return dict(weights=state['weights'],footprint_bytes=sum(r[1] for r in values),
                    metal=state['memory_actual'],experts=state.get('streamed_experts') or {})
    before=allocation()
    release(int(base.rsplit(':',1)[1]),family(pid))
    time.sleep(.5)
    idle=allocation()
    case='restore'
    row=send('restore',chat([user('What is 27 + 15? Reply with the number only.')],12))
    restored=allocation()
    result['release']=dict(before=before,idle=idle,restored=restored)
    result['checks']['release']=dict(released=idle['weights']['released'],
        smaller=idle['footprint_bytes']<before['footprint_bytes'],
        restored=not restored['weights']['released'] and restored['weights']['restores']>before['weights']['restores'],
        complete=restored['experts'].get('experts')==10240 and restored['experts'].get('staging_bytes')==STAGING_BYTES,
        correct=row['output'].strip()=='42')
    result['passed']=all(all(c.values()) for c in result['checks'].values())


def run(path,cap,full,verify_rows,ctx,lengths,profile='balanced',practical=False,source_review=False):
    if not usage(os.getpid()) or (available_mib() or 0)<4096:
        raise SystemExit('Insufficient headroom or unavailable process counters')
    result=dict(samples=[],sample_fields=['seconds','processes','rss_bytes','footprint_bytes','read_bytes','sum_lifetime_peak_bytes'],
                headroom_mib=[],vm_pages=[],metal_cap_M=cap,completed=False,suite=full,
                ctx=ctx,context_lengths=lengths,source_review=source_review,
                profile=profile,page_size=os.sysconf('SC_PAGESIZE'))
    path.parent.mkdir(parents=True,exist_ok=True)

    def save():
        tmp=path.with_suffix('.partial')
        tmp.write_text(json.dumps(result,indent=2)+'\n')
        tmp.replace(path)

    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    base=f'http://127.0.0.1:{port}'
    args=[sys.executable,str(ROOT/'tools/run_peer.py'),'--port',str(port),'--memory-profile',profile,
          '--ctx',str(ctx),'--verify-rows',verify_rows]
    if cap is not None:
        args += ['--metal-mib',str(cap)]
    result['arguments']=args
    with path.with_suffix('.log').open('w') as log:
        proc=subprocess.Popen(args,stdout=log,stderr=log,start_new_session=True)
        stop=threading.Event()
        monitor=threading.Thread(target=measure,args=(proc,result,stop))
        monitor.start()
        try:
            result['model_ids']=wait_for_peer(proc,base)
            if practical:
                workflows(base,result,save,path.with_suffix('.log'),proc.pid)
            else:
                suite(base,result,save,proc.pid)
            result['status']=call(base+'/status',timeout=6)
            if practical:
                result['completed']='guard' not in result
            elif lengths:
                result['completed']=len(result['runs'])==len(lengths) and 'guard' not in result
                result['passed']=all(r['exact_retrieval'] for r in result['runs'])
            else:
                timings=result['response']['timings']
                result['completed']=timings['predicted_n']==128 and timings['prompt_n']==54 and timings['cache_n']==0 and 'guard' not in result
        except Exception as e:
            result['error']=str(e)
            raise
        finally:
            stop.set()
            monitor.join()
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=25)
            log.flush()
            logfile=path.with_suffix('.log')
            counts=worker_log_counts(logfile) if logfile.stat().st_size else {'missing_log':True}
            result.update(counts)
            if any(counts.values()):
                result['completed']=False
            if result['samples']:
                result['peaks']=dict(zip(result['sample_fields'][1:],map(max,list(zip(*result['samples']))[1:])))
            save()
            print(path,result.get('speed'),result.get('peaks'),result.get('guard'))
    if not result['completed']:
        raise SystemExit('benchmark rejected, inspect the engine log and counters')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    tests=p.add_mutually_exclusive_group()
    tests.add_argument('--suite',action='store_true')
    tests.add_argument('--practical',action='store_true',help='run tool, JSON, streaming, cancellation and history tests')
    tests.add_argument('--context-lengths',type=int,nargs='+',default=[],help='long log retrieval, reserving 16 tokens for output')
    tests.add_argument('--source-lengths',type=int,nargs='+',default=[],help='local source review, reserving 256 tokens for output')
    p.add_argument('--ctx',type=int,default=4096)
    p.add_argument('--memory-profile',choices=PROFILES,default='balanced',
                   help='launcher profile, tests also stop at 10 GB combined footprint')
    p.add_argument('--verify-rows', choices=('auto','all'), default='auto')
    p.add_argument('--metal-mib','--metal-mb',type=int,choices=range(3500,8513),metavar='MIB')
    a=p.parse_args()
    if not 128<=a.ctx<=32768 or any(not 128<=n<=a.ctx for n in a.context_lengths):
        p.error('context sizes must fit in --ctx, up to 32768')
    if any(not 2048<=n<=a.ctx for n in a.source_lengths):
        p.error('source prompts require at least 2048 tokens and must fit --ctx')
    run(a.out,a.metal_mib,a.suite,a.verify_rows,a.ctx,a.source_lengths or a.context_lengths,
        a.memory_profile,a.practical,bool(a.source_lengths))
