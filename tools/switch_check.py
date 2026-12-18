"""Exercise the loopback model switch and record whole-process memory and PID evidence."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from bench import call, streaming, tool_test, wait_for_server, worker_log_counts
from budgets import LIMITS, MIB, available_mib, pressure_high
from peer_bench import family, measure, usage
from prefix_bench import swap_used_mib
from reliability import chat, owned_reader
from switch import CHAT, HOST, MODELS, ephemeral_port


def sample_worker(read):
    live=read()
    if (not live['memory_audit']['valid'] or not live['metal']['healthy'] or
            live['memory_actual']['peak_bytes']<=0):
        raise RuntimeError('missing Metal evidence or failed worker audit')
    return {k:live[k] for k in ('memory_actual','memory_pressure','thermal_state','requests','instance')}


def exercise(proc, base, result, known, switches=2, duration=0, persistent=False):
    result['models'] = call(base+'/v1/models')['data']
    initial = result['initial'] = call(base+'/status')
    if (initial['proxy_pid'] != proc.pid or initial['starts'] or
            {row['id'] for row in result['models']} != set(MODELS)):
        raise RuntimeError('wrong or already busy proxy')
    begin=time.monotonic()
    count=requests=0
    fresh={}
    while count<=switches or time.monotonic()-begin<duration:
        model=('qwen4-35b-a3b','inkling-2-mini')[count%2]
        count+=1
        row = dict(model=model, sample_start=len(result['samples']))
        result['runs'].append(row)
        start = time.monotonic()
        try:
            row['sse'] = streaming(base+CHAT, model,strict=True)
        except RuntimeError as error:
            # Keep exercising the swap back after a malformed or empty stream.
            row['sse_error'] = str(error)
        row['switch_and_sse_s'] = time.monotonic()-start
        state = row['after_sse'] = call(base+'/status')
        row['surviving_previous_pids'] = sorted(p for p in known if usage(p))
        if (row['surviving_previous_pids'] or state['proxy_pid'] != proc.pid or
                state['active_model'] != model or state['starts'] != count or
                state['launcher_pid'] not in family(proc.pid)):
            raise RuntimeError('wrong model or previous worker still alive')
        pids = family(state['launcher_pid'])
        known.update(pids)
        row['pids'] = sorted(pids)
        if state['server_pid'] not in pids:
            raise RuntimeError('server outside guarded process tree')
        row['tool'] = tool_test(base+CHAT, model,strict=True)
        requests+=2
        read=owned_reader(state,proc.pid)
        row['worker']=sample_worker(read)
        if persistent:
            # Identical bytes and project. Distinct model namespaces must survive switching.
            prompt='The release key is COBALT.\n'+''.join(
                f'Build record {n}: completed.\n' for n in range(415))+'Repeat only the release key.'
            prefix=row['prefix']=chat(base+CHAT,model,prompt)
            requests+=1
            if model in fresh:
                if (prefix['text']!=fresh[model] or prefix['cached']<=0 or
                        not state['disk']['taken_back']['states']):
                    raise RuntimeError('state not restored after switching')
            elif prefix['cached'] or prefix['text'].strip()!='COBALT':
                raise RuntimeError('incorrect or nonfresh first answer')
            fresh[model]=prefix['text']
        if duration and count>switches:
            # Continue in five minute blocks on one worker to exercise both warm reuse
            # and long-lived resource ownership. Never turn idle preflight into run time.
            end=min(begin+duration,time.monotonic()+300)
            row['session']=[]
            while time.monotonic()<end:
                n=11+len(row['session'])%19
                turn=dict(answer=chat(base+CHAT,model,
                    f'In Python, what does print(len(list(range({n})))) output? Answer with the number alone.',
                    salt=f'loop-{count}'),stream=streaming(base+CHAT,model,strict=True),tool=tool_test(base+CHAT,model,strict=True),
                    elapsed_s=time.monotonic()-begin,worker=sample_worker(read))
                requests+=3
                row['session'].append(turn)
                if (turn['stream'].strip()!='OK' or not turn['tool']['pass'] or
                        turn['answer']['text'].strip()!=str(n)):
                    raise RuntimeError('mixed session answer mismatch')
                time.sleep(min(5,max(0,end-time.monotonic())))
        after = row['after_tool'] = call(base+'/status')
        row['sample_end'] = len(result['samples'])
        result.update(switches=count-1,elapsed_s=time.monotonic()-begin,requests=requests)
        print(count,model,round(result['elapsed_s'],2),requests,flush=True)
        if any(state[k] != after[k] for k in ('starts', 'server_pid', 'launcher_pid', 'active_model')):
            raise RuntimeError('same-model requests did not reuse a worker')
        if after['completed']!=requests or after['errors'] or after['cancelled']:
            raise RuntimeError('unexpected request counters')
    if count-1<switches or result['elapsed_s']<duration:
        raise RuntimeError('unexpected request counters')
    if any(row.get('sse','').strip()!='OK' for row in result['runs']):
        raise RuntimeError('SSE check failed')
    if not all(row['tool']['pass'] for row in result['runs']):
        raise RuntimeError('tool call check failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ctx', type=int, default=16384)
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--memory-profile', choices=LIMITS, default='balanced')
    parser.add_argument('--switches',type=int,default=2)
    parser.add_argument('--duration-minutes',type=int,default=0)
    parser.add_argument('--cache',type=Path,help='new synthetic persistent cache for restart checks')
    parser.add_argument('--wait',type=int,default=0)
    args = parser.parse_args()
    if args.switches<1 or args.wait<0 or (args.duration_minutes and not 120<=args.duration_minutes<=240):
        parser.error('positive switch count, nonnegative wait and 120..240 minutes for endurance required')
    if args.cache and (args.cache.exists() or args.switches<3):
        parser.error('use an unused synthetic cache path and at least three switches')
    duration=args.duration_minutes*60
    args.out.parent.mkdir(exist_ok=True, parents=True)
    log=args.out.with_suffix('.log')
    if args.out==log or args.out.exists() or log.exists():
        parser.error('choose a new JSON capture')
    deadline=time.monotonic()+args.wait
    while True:
        free,high=available_mib(),pressure_high()
        if (free or 0)>=7600 and not high:
            break
        if time.monotonic()>=deadline:
            with args.out.open('x') as f:
                json.dump(dict(completed=False,started=False,settings=vars(args),available_mib=free,
                    pressure_high=high,required_mib=7600,epoch=time.time()),f,default=str,indent=2)
            raise SystemExit(f'need 7600 MiB and normal pressure, observed {free} MiB, pressure high {high}')
        time.sleep(4)
    port = args.port or ephemeral_port()
    base = f'http://{HOST}:{port}'
    cmd = [sys.executable, str(Path(__file__).with_name('switch.py')), '--ctx', str(args.ctx),
           '--port', str(port), '--memory-profile', args.memory_profile,'--inkling-thinking-budget','0']
    if args.cache:
        cmd+=['--persistent-cache','--cache-dir',str(args.cache.absolute()),'--disk-gib','4',
              '--project','switch-qualification']
    result = dict(command=cmd, completed=False, samples=[], runs=[], headroom_mib=[], vm_pages=[],
                  requested_switches=args.switches,requested_seconds=duration,uninterrupted=True,
                  min_host_mib=768,max_swapout_mib=256,max_seconds=duration+max(900,180*(args.switches+1)),
                  page_size=os.sysconf('SC_PAGESIZE'),swap_start_mib=swap_used_mib(),
                  process_cap=LIMITS[args.memory_profile]*MIB,
                  sample_fields=['seconds','processes','rss_bytes','footprint_bytes',
                                 'read_bytes','sum_lifetime_peak_bytes'])
    stop = threading.Event()
    known = set()
    # Convert external termination to the same cleanup path as Ctrl-C.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.default_int_handler)
    with log.open('x') as output:
        proc = subprocess.Popen(cmd, stdout=output, stderr=output, start_new_session=True)
        result['proxy_pid'] = proc.pid
        monitor = threading.Thread(target=measure, args=(proc, result, stop), daemon=True)
        monitor.start()
        try:
            wait_for_server(proc, base, log)
            exercise(proc, base, result, known,args.switches,duration,bool(args.cache))
        except (Exception, KeyboardInterrupt) as error:
            result['error'] = repr(error)
        finally:
            for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
                signal.signal(sig, signal.SIG_IGN)
            known.update(family(proc.pid))
            proc.terminate()
            try:
                result['returncode'] = proc.wait(timeout=70)
            except subprocess.TimeoutExpired:
                # The proxy's own graceful shutdown normally takes < 25 s.
                # Only signal live members of its current child tree on timeout.
                result['error'] = 'proxy shutdown timed out'
                children = family(proc.pid)-{proc.pid}
                known.update(children)
                for pid in children:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                proc.kill()
                result['returncode'] = proc.wait()
            stop.set()
            monitor.join()
            result['swap_stop_mib']=swap_used_mib()
            result['remaining_pids'] = sorted(p for p in known if usage(p))
            if result['samples']:
                result['peaks'] = dict(zip(result['sample_fields'][1:], map(max, list(zip(*result['samples']))[1:])))
            try:
                result['log_counts'] = worker_log_counts(log)
            except ValueError as error:
                result['error'] = repr(error)
            result['completed'] = ('error' not in result and 'guard' not in result and 'peaks' in result
                                   and not result['remaining_pids'] and not result['returncode']
                                   and not any(result['log_counts'].values()))
            args.out.write_text(json.dumps(result, indent=2)+'\n')
            print(args.out, result['completed'], result.get('peaks'), result.get('error'), result.get('guard'))
    return 0 if result['completed'] else 1


if __name__ == '__main__':
    sys.exit(main())
