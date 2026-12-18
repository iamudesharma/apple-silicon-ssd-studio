"""End-to-end stability probes. Uses only isolated loopback servers and a private synthetic cache."""
import argparse
import fcntl
import http.client
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import secrets
import socket
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from bench import CLIENT, answer_budget, call, request, streaming, tool_test, wait_for_server, worker_log_counts
from budgets import MIB, LIMITS, available_mib, pressure_high
from peer_bench import family, measure, usage
from peer_models import TARGETS
from prefix_bench import swap_used_mib
from run import ROOT
from switch import CHAT, HOST, ephemeral_port, read_local


def require(test, reason):
    if not test:
        raise RuntimeError(reason)


def save(path, data):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,ensure_ascii=False)+'\n')
    tmp.replace(path)


def chat(url, model, content, project='app', salt='one', limit=30):
    payload=answer_budget(dict(model=model,messages=[dict(role='user',content=content)],
                               cache_salt=salt,temperature=0,seed=42,max_tokens=limit))
    req=urllib.request.Request(url,data=json.dumps(payload).encode(),
              headers={'Content-Type':'application/json','X-Q4-Project':project})
    start=time.monotonic()
    with CLIENT.open(req,timeout=360) as reply:
        body=json.load(reply)
    choice,=body['choices']
    msg=choice['message']
    require('error' not in body and body['model']==model and choice['index']==0 and
            choice['finish_reason']=='stop' and msg['role']=='assistant' and
            not msg.get('tool_calls') and isinstance(msg['content'],str),'unexpected chat result')
    t=body['timings']
    require(t['cache_n']==body['usage']['prompt_tokens_details']['cached_tokens'] and
            0<=t['cache_n']<=t['prompt_n'] and t['prompt_n']==body['usage']['prompt_tokens'] and
            t['cache_n']+body['metrics']['prefill']['tokens']==t['prompt_n'],
            'prefix counters disagree')
    return dict(text=body['choices'][0]['message']['content'],wall_s=time.monotonic()-start,
                timings=t, details=body['usage']['prompt_tokens_details'],
                cached=t['cache_n'],fresh=body['metrics']['prefill']['tokens'],
                ttft_ms=body['metrics']['request_latency']['ttft_ms'])


def owned_reader(status,proxy):
    """Read the private worker's existing telemetry, without exposing another endpoint."""
    launcher=status['launcher_pid']
    pid=status['server_pid']
    require(proxy==status['proxy_pid'] and launcher in family(proxy)-{proxy}
            and pid in family(launcher)-{launcher},'unowned worker')
    cmd=subprocess.check_output(['/bin/ps','-ww','-p',str(launcher),'-o','command='],text=True)
    match=re.search(r'\brun_peer\.py .*?--port (\d+)\b',cmd)
    require(match,'missing private listener')
    port=int(match[1])
    instance=None
    def read():
        nonlocal instance
        state=read_local(port,'/status')
        identity=state['instance']
        require(identity['pid']==pid and pid in family(launcher) and launcher in family(proxy)
                and identity['id'] and (not instance or instance==identity['id']),'worker changed')
        instance=identity['id']
        return state
    return read


def abort_prefill(base,model,prompt,read,capture,*,before_units=None):
    """Disconnect only during confirmed work. Hold seven incomplete POSTs while the eighth runs."""
    port=int(base.rsplit(':',1)[1])
    client=http.client.HTTPConnection(HOST,port,timeout=10)
    body=answer_budget(dict(model=model,stream=True,temperature=0,max_tokens=64,
                            messages=[dict(role='user',content=prompt)],cache_salt=secrets.token_hex(16)))
    held=[]
    try:
        client.request('POST',CHAT,json.dumps(body),{'Content-Type':'application/json'})
        deadline=time.monotonic()+60
        request_id=None
        while time.monotonic()<deadline:
            state=read()
            active=state['active_requests']
            require(len(active)<=1,'unexpected concurrent worker requests')
            if active:
                lane=active[0]
                identity=lane.get('id')
                require((before_units is None or identity) and request_id in (None,identity),
                        'prefill request changed')
                request_id=identity
                require(not lane['generated_tokens'] and lane['phase']!='decode','missed prefill')
                # Scheduler::complete counts each finished pass, but commits
                # prompt_processed only after the last pass of the group.
                units=state['scheduler']['prefill_units'] if before_units is not None else None
                if lane['phase']=='prefill' and (lane['prompt_processed']>0 or
                        (units is not None and units>before_units)):
                    capture.update(first_progress=lane,prefill_units_before=before_units,
                                   prefill_units_at_progress=units)
                    break
            elif request_id is not None:
                raise RuntimeError('prefill request disappeared')
            time.sleep(.05)
        else:
            raise RuntimeError('prefill not observed')
        for _ in range(7):
            conn=socket.create_connection((HOST,port),timeout=5)
            held.append(conn)
            conn.sendall(f'POST {CHAT} HTTP/1.1\r\nHost: {HOST}:{port}\r\nContent-Length: 2\r\n\r\n{{'.encode())
        # An invalid empty object cannot enqueue inference if the queue is not yet saturated.
        for _ in range(20):
            try:
                call(base+CHAT,{},timeout=3)
            except urllib.error.HTTPError as error:
                with error:
                    if error.code==429:
                        capture['overflow_status']=429
                        break
            time.sleep(.03)
        active=read()['active_requests']
        capture['at_disconnect']=active
        require(len(active)==1 and active[0]['phase']=='prefill' and active[0]['generated_tokens']==0
                and active[0].get('id')==request_id
                and active[0]['prompt_processed']<active[0]['prompt_tokens'],'missed prefill')
        require(capture.get('overflow_status')==429,'ninth request was not refused')
    finally:
        client.close()
        for conn in held:
            conn.close()


def cancellation(base,model,prompt,proc_pid,stage,capture):
    before=call(base+'/status')
    read=owned_reader(before,proc_pid)
    start=read()
    if stage=='prefill':
        require(not start['active_requests'],'expected an idle worker before prefill')
        abort_prefill(base,model,prompt,read,capture,before_units=start['scheduler']['prefill_units'])
    else:
        abort_stream(base+CHAT,model)
    disconnected=time.monotonic()
    for _ in range(200):
        status=call(base+'/status')
        live=read()
        if (status['cancelled']>before['cancelled'] and not status['busy'] and not live['active_requests']
                and live['requests']['cancelled']>start['requests']['cancelled']):
            capture.update(drain_s=time.monotonic()-disconnected,proxy=status,
                           requests_before=start['requests'],requests_after=live['requests'])
            return
        time.sleep(.1)
    raise RuntimeError(stage+' cancellation did not drain both proxy and worker')


def abort_stream(url,model):
    body=answer_budget(dict(model=model,stream=True,temperature=0,max_tokens=256,
                            messages=[dict(role='user',content='List all the numbers from 1 to 120 in order.')]))
    with request(url,body,timeout=180) as output:
        for line in output:
            if not line.startswith(b'data:') or b'[DONE]' in line:
                continue
            for c in json.loads(line[5:]).get('choices',[]):
                if c['delta'].get('content'):
                    return
    raise RuntimeError('missing text on cancelled request')


def reasoning_checks(base, dest):
    """Require a valid bounded answer and a client error for contradictory inputs."""
    alias=TARGETS['qwen4'].alias
    result=json.loads((dest/'fidelity.json').read_text())['models'][alias]
    bounded=next(r for r in result['rows'] if r['name']=='bounded_reasoning')
    require(bounded['passed'] and bounded['separate_reasoning'],'bounded reasoning regression')
    outcomes=[]
    for invalid in (dict(reasoning_effort='low',chat_template_kwargs=dict(enable_thinking=False)),
                    dict(thinking_token_budget=-1),dict(reasoning_effort='invalid')):
        try:
            call(base+CHAT,dict(model=alias,messages=[dict(role='user',content='What is 1+1?')],
                                max_tokens=8,temperature=0,**invalid))
        except urllib.error.HTTPError as error:
            with error:
                outcomes.append(dict(settings=invalid,status=error.code))
        else:
            outcomes.append(dict(settings=invalid,status=200))
    return outcomes


def cli(port, key, dest, mode, ctx=16384):
    if mode=='coding-session':
        from release_stream import coding_session
        return coding_session(port,key,dest/'coding-session.json',ctx)
    if mode=='fidelity':
        argv=['fidelity.py','--base',f'http://{HOST}:{port}','--timeout','360']
    else:
        argv=['opencode_stream.py','--port',str(port),'--tokens','512','--ctx',str(ctx)]
        if mode=='fixture':
            argv.append('--fixture')
        else:
            argv+=['You are reviewing a change to payments. What is 27 + 15? Give the result and explain it in two short sentences.',
                   'Now double the result and explain how to check it in one short sentence.',
                   'Subtract the original sum from the doubled value. Explain why in one sentence.']
    with (dest/(mode+'.log')).open('x') as out:
        result=subprocess.run([sys.executable,'-B',str(ROOT/'tools'/argv[0]),*argv[1:],
                               '--model',key,'--out',str(dest/(mode+'.json'))],
                              stdout=out,stderr=out,timeout=1200)
    return result.returncode


def exercise(base,key,phase,data,proc_pid):
    model=TARGETS[key].alias
    url=base+CHAT
    # Preserve exact user bytes. Compare the same question across salt and
    # project boundaries, including a previous prefix that is no longer valid.
    paragraph=''.join(f'Build record {i}: completed.\n' for i in range(415))
    root='The release key is COBALT.\n'+paragraph+'Repeat only the release key.'
    rows=data['rows']
    rows['base']=chat(url,model,root)
    print(phase, key, rows['base']['cached'],rows['base']['text'][:40],flush=True)
    require(rows['base']['text'].strip()=='COBALT','incorrect baseline answer')
    if phase=='config':
        require(rows['base']['text']==data['control']['text'],'incompatible configuration answer changed')
    if phase in ('restore','damage','torn','config'):
        rows['fresh']=chat(url,model,root,salt=secrets.token_hex(16))
        rows['replay']=chat(url,model,root)
        require(rows['base']['text']==rows['fresh']['text']==rows['replay']['text'] and
                not rows['fresh']['cached'] and rows['replay']['cached']>0,'replay mismatch')
        require((rows['base']['cached']>0) if phase=='restore' else (rows['base']['cached']==0),
                'wrong first cache result after restart')
        return
    require(not rows['base']['cached'],'dirty test cache')
    if phase=='seed':
        return
    rows['hot']=chat(url,model,root)
    rows['isolated']=chat(url,model,root,project='another')
    rows['conversation']=chat(url,model,root,salt='two')
    require(rows['hot']['cached']>0 and not rows['isolated']['cached'] and
            not rows['conversation']['cached'],'invalid project or conversation hit')
    require(len({r['text'] for r in rows.values()})==1,'cross-session mismatch')
    for name,branch in [('early',root.replace('COBALT','OCHRE')),
                        ('middle',root.replace('Build record 320:', 'The release key has changed to OCHRE. Build record 320:'))]:
        row=rows[name]=chat(url,model,branch)
        fresh=rows[name+'_fresh']=chat(url,model,branch,salt=secrets.token_hex(16))
        require(not fresh['cached'] and fresh['text']==row['text'] and row['text'].strip()=='OCHRE',
                name+' branch mismatch')
    rows['return']=chat(url,model,root)
    require(rows['base']['text']==rows['return']['text'] and rows['return']['cached']>0,
            'branch contaminated or lost original')
    for stage in ('prefill','generation'):
        capture=data[stage+'_cancel']={}
        cancellation(base,model,root,proc_pid,stage,capture)
        require(streaming(url,model,strict=True).strip()=='OK','failed recovery from '+stage)
    with ThreadPoolExecutor(max_workers=3) as pool:
        def queued(i):
            return chat(url,model,f'What is {23+i} plus 9? Answer with the number alone.',salt='queue-'+str(i))
        rows['queue']=list(pool.map(queued,range(3)))
    require([r['text'].strip() for r in rows['queue']]==['32','33','34'],'queued answers crossed or failed')
    require(call(base+'/status')['starts']==1,'ordinary cancellation replaced worker')
    for i in range(3):
        require(streaming(url,model,strict=True).strip()=='OK','streaming mismatch')
    data['tool']=tool_test(url,model,strict=True)
    require(data['tool']['pass'],'lookup call failed')


def config_control(opts):
    from cache_damage import inspect
    evidence=json.loads(opts.restored.read_text())
    args=evidence['args']
    cached=opts.cache.absolute()
    require(evidence['completed'] and evidence['model']==opts.model and evidence['phase']=='restore'
            and evidence['rows']['base']['cached']>0 and not evidence['rows']['fresh']['cached']
            and '--verify-rows' not in args and args[args.index('--cache-dir')+1]==str(cached)
            and evidence['cache_identity']==[cached.stat().st_dev,cached.stat().st_ino]
            and (args[args.index('--inkling-trial-sha256')+1] if '--inkling-trial-sha256' in args else None)
                 ==opts.inkling_trial_sha256,'missing compatible restore control')
    return dict(reference=str(opts.restored),text=evidence['rows']['fresh']['text'],source=inspect(cached))


def run(opts, native=False):
    key=opts.model
    dest=opts.out
    dest.mkdir(parents=True,exist_ok=False)
    cache=opts.cache.absolute() if opts.cache else None
    if opts.phase=='restore' and not cache.is_dir():
        raise SystemExit('missing cache for restart')
    port=ephemeral_port()
    base=f'http://{HOST}:{port}'
    cmd=[sys.executable,'-B',str(ROOT/'tools/switch.py'),'--port',str(port),
         '--persistent-cache','--cache-dir',str(cache),'--disk-gib','3',
         '--memory-profile','balanced','--project','regression-fixture',
         '--inkling-thinking-budget','0']
    if opts.phase=='wake':
        cmd[2:3]=[str(ROOT/'tools/wake_check.py'),str(dest/'jump')]
    if opts.inkling_trial_sha256:
        cmd+=['--inkling-trial-sha256',opts.inkling_trial_sha256]
    if opts.phase=='config':
        cmd+=['--verify-rows','all']
    if opts.metal_mib:
        cmd+=['--'+key+'-metal-mib',str(opts.metal_mib)]
    if native:
        cmd=[sys.executable,'-B',str(ROOT/'tools/run.py'),'--port',str(port),
             '--memory-mib','4096','--cache-mib','640','--ctx','8192','--stats']
        if not opts.serial:
            cmd+=['--dflash2']
        if opts.phase in ('native-fidelity','native-coding'):
            cmd+=['--no-cache-prompt']
    data=dict(args=cmd,model=key,phase=opts.phase,completed=False,rows={},samples=[],
              vm_pages=[],headroom_mib=[],page_size=os.sysconf('SC_PAGESIZE'),max_seconds=4800,
              process_cap=LIMITS['balanced']*MIB,min_host_mib=768,max_swapout_mib=256,
              sample_fields=['seconds','processes','rss_bytes','footprint_bytes','read_bytes','sum_lifetime_peak_bytes'])
    needed=max(opts.start_mib or 0,6800 if key=='qwen4' else 7100 if opts.inkling_trial_sha256 else 7600)
    if native:
        needed=max(4608,opts.start_mib or 0)
        data.update(process_cap=4096*MIB,max_swapout_mib=128)
    if opts.phase=='config':
        data['control']=config_control(opts)
    deadline=time.monotonic()+opts.wait
    while (available_mib() or 0)<needed or pressure_high():
        if time.monotonic()>=deadline:
            data.update(error='insufficient launch headroom or pressure',start_mib=needed,
                        available_mib=available_mib(),pressure=pressure_high())
            save(dest/'session.json',data)
            raise SystemExit(f'headroom below {needed} MiB, no model started')
        time.sleep(4)
    data['swap_before_mib']=swap_used_mib()
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,signal.default_int_handler)
    done=threading.Event()
    log=dest/'switch.log'
    known=set()
    output=dest/'session.json'
    with log.open('x') as out:
        proc=subprocess.Popen(cmd,stdout=out,stderr=out,start_new_session=True)
        def monitor():
            try:
                measure(proc,data,done)
            except Exception as e:
                data['guard']=repr(e)
                proc.terminate()
        thread=threading.Thread(target=monitor,daemon=True)
        thread.start()
        try:
            wait_for_server(proc,base,log)
            if opts.phase in ('coding','native-coding'):
                from release_coding import run as run_coding
                report=run_coding(base,TARGETS[key].alias,dest/'coding.json')
                data['coding']={k:v for k,v in report.items() if k!='cases'}
                require(report['completed'] and not report['errors'],'coding harness error')
            elif native:
                data['cli']={}
                for name in (('fidelity',) if opts.phase=='native-fidelity' else
                             ('coding-session',) if opts.phase=='native-session' else ('stream','fixture')):
                    data['cli'][name]=cli(port,key,dest,name,8192)
                    save(output,data)
                    require(proc.poll() is None and 'guard' not in data,'server unavailable')
                if opts.phase=='native-fidelity':
                    data['invalid']=reasoning_checks(base,dest)
                    require(all(r['status']==400 for r in data['invalid']),'invalid reasoning request handling')
            elif opts.phase=='wake':
                from wake_check import exercise as check_wake
                check_wake(base,TARGETS[key].alias,proc.pid,dest,data)
            elif opts.phase in ('stress','seed','restore','damage','torn','config'):
                exercise(base,key,opts.phase,data,proc.pid)
            else:
                data['cli']={}
                for name in ('fidelity','stream','fixture','coding-session'):
                    data['cli'][name]=cli(port,key,dest,name)
                    status=call(base+'/status')
                    save(output,data)
                    print(name,data['cli'][name],status['completed'],status['errors'],flush=True)
                    require(status['active_model'] and 'guard' not in data,'worker unavailable')
            # Refresh disk status through the owned worker after the last
            # decode. The switch otherwise reports the pre-request snapshot.
            if opts.phase in ('restore','damage','torn','config','stress','seed'):
                call(base+CHAT+'/count_tokens',dict(model=TARGETS[key].alias,
                     messages=[dict(role='user',content='status')]))
            if not native:
                data['final']=call(base+'/status')
                require(data['final']['disk']['persistent'],'cache not persistent')
                data['cache_identity']=[cache.stat().st_dev,cache.stat().st_ino]
                # Take the final readings from the verified child. The switch
                # itself normally records disk state only before forwarding.
                state=owned_reader(data['final'],proc.pid)()
                data['worker']={k:state[k] for k in ('instance','memory_actual','memory_pressure',
                    'thermal_state','requests','streamed_experts','state','kv','disk','metal')}
                require(state['memory_audit']['valid'] and state['metal']['healthy']
                        and state['memory_actual']['peak_bytes']>0,'worker memory or Metal audit failed')
            if opts.phase in ('damage','torn'):
                data['damage']=opts.damage
                counter='cut_copies' if opts.phase=='torn' else 'checksum_failures'
                require(data['final']['disk']['damage'][counter]>0,'missing '+counter+' on replay')
            if opts.phase=='restore':
                require(data['final']['disk']['taken_back']['states']>0,'no states adopted on restart')
            known=family(proc.pid)
            if opts.crash:
                # Only stop the private frontend identified as a live child.
                pid=data['final']['server_pid']
                require(pid in known-{proc.pid},'unowned worker')
                os.kill(pid,signal.SIGKILL)
                for _ in range(180):
                    if not call(base+'/status')['active_model']:
                        break
                    time.sleep(.1)
                data['after_crash']=chat(base+CHAT,TARGETS[key].alias,'Reply with OK only.')
                require(data['after_crash']['text'].strip()=='OK' and call(base+'/status')['starts']==2,
                        'worker recovery failed')
            data['completed']=True
        except (Exception,KeyboardInterrupt) as e:
            data['error']=str(e)
        finally:
            known.update(family(proc.pid))
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                data['guard']='shutdown timeout'
                for pid in family(proc.pid)-{proc.pid}:
                    try:
                        os.kill(pid,signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                proc.kill()
                proc.wait()
            done.set()
            thread.join()
            data['swap_after_mib']=swap_used_mib()
            data['remaining']=sorted(pid for pid in known if usage(pid))
            data['logs']=worker_log_counts(log) if log.stat().st_size else {'missing':True}
            if data['samples']:
                data['peaks']=dict(zip(data['sample_fields'][1:],map(max,list(zip(*data['samples']))[1:])))
            data['returncode']=proc.returncode
            if proc.returncode not in ((0,-signal.SIGTERM) if native else (0,)) or data['remaining'] or data.get('guard') or any(data['logs'].values()) or any(data.get('cli',{}).values()):
                data['completed']=False
            save(output,data)
            print(dest,data['completed'],data.get('guard'),data.get('error'),data['remaining'],flush=True)
    return 0 if data['completed'] else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=TARGETS,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--restored',type=Path,help='prior successful restore session.json for config isolation')
    parser.add_argument('--phase',choices=['stress','seed','restore','damage','torn','config','wake','client','coding','native-coding','native-client','native-session','native-fidelity'],required=True)
    parser.add_argument('--serial', action='store_true',help='native reference without speculative decoding')
    parser.add_argument('--inkling-trial-sha256')
    parser.add_argument('--metal-mib',type=int)
    parser.add_argument('--wait',type=int,default=0,help='maximum wait for launch headroom in seconds')
    parser.add_argument('--start-mib',type=int)
    parser.add_argument('--crash',action='store_true',help='interrupt the private frontend and check relaunch')
    args=parser.parse_args()
    if bool(args.restored)!=(args.phase=='config'):
        parser.error('--config test phase requires --restored evidence from the same cache')
    if args.phase.startswith('native-'):
        if args.model!='qwen4' or args.crash or args.cache or args.inkling_trial_sha256 or args.metal_mib:
            parser.error('native client probe needs Qwen without peer flags')
        from prepare_peer import BASE
        with (BASE/'peer.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            sys.exit(run(args,native=True))
    if args.serial:
        parser.error('serial control is available only on the native path')
    if not args.cache:
        parser.error('provide a private synthetic --cache directory')
    if args.phase in ('damage','torn'):
        from cache_damage import damaged_copy
        with damaged_copy(args.cache,torn=args.phase=='torn') as (args.cache,args.damage):
            result=run(args)
            if not result:
                args.phase='restore'
                args.out=args.out.with_name(args.out.name+'-rebuilt')
                args.crash=False
                result=run(args)
            sys.exit(result)
    sys.exit(run(args))
