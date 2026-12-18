"""Exercise the native loopback API. Record actual model responses and cumulative counters."""
import json
import math
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from run import MODEL_ID, ROOT, command, parser


def worker_log_counts(path):
    """The frontend can return successful HTTP responses after retrying a crashed worker."""
    log = path.read_text(errors='replace')
    if not log.strip():
        raise ValueError(f'{path} empty engine log')
    return dict(engine_restarts=log.count('Engine failed'),
                retries=log.count('Retry · request'),
                transport_failures=log.count('native transport stopped'))


SPEED = ('Write a Python function called deduplicate that removes duplicate strings while '
         'preserving their order. Include type annotations, explain its time complexity, '
         'then give three test cases.')
WORKLOADS = [
    ('cold', SPEED,128),
    ('warm', SPEED,128),
    ('sustained', SPEED,512),
    ('debug', 'Write a detailed debugging guide with Python examples and tests for finding and fixing a race condition in a shared in-memory counter.',512),
    ('conversation','Explain how clouds form to a curious ten year old. Include two simple examples.',256),
    ('reasoning','You have nine identical looking balls, one heavier than the others. How can you find it in exactly two balance-scale weighings? Explain why your strategy works.',256),
    ('math','Show how to find the sum of multiples of 3 or 5 below 1,000 without double counting. Include the exact value.',256),
]
CASES = json.loads((ROOT/'tests/cases.json').read_text())
CLIENT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(url,payload=None,timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url,data=data,headers={'Content-Type':'application/json'})
    return CLIENT.open(req,timeout=timeout)


def call(url,payload=None,timeout=300):
    with request(url,payload,timeout) as res:
        return json.load(res)


def wait_for_server(proc,base,log):
    deadline = time.monotonic()+180
    while proc.poll() is None:
        try:
            if call(base+'/health',timeout=2).get('status')=='ok':
                models = call(base+'/v1/models')['data']
                if not any(x['id']==MODEL_ID for x in models):
                    raise RuntimeError(f'unexpected models: {models}')
                return
        except OSError:
            pass
        if time.monotonic()>deadline:
            raise TimeoutError('startup timed out')
        time.sleep(.2)
    raise RuntimeError('startup failed\n'+log.read_text(errors='replace')[-2500:])


def snapshot(log):
    stats = []
    for line in log.read_text(errors='replace').splitlines():
        if 'q4_stats {' in line:
            stats.append(json.JSONDecoder().raw_decode(line.split('q4_stats ',1)[1])[0])
    if not stats:
        raise RuntimeError('missing Q4 streaming counters')
    return stats


def valid_decode_count(timing, metrics, steps):
    """Splash can emit a batch before the decode interval starts (server/metrics.py).

    Only credit a larger first batch when the server's measured interval
    and both rate fields independently agree with the post-first count.
    """
    n = timing['predicted_n']
    if type(n) is not int or type(steps) is not int or not 0 <= steps < n:
        return False
    if steps == n-1:
        return True
    latency = metrics.get('request_latency', {})
    ms = timing['predicted_ms']
    if (not math.isfinite(ms) or ms < 0 or latency.get('first_token_to_done_ms') != ms
            or metrics.get('decode', {}).get('tokens') != steps):
        return False
    if not steps:
        return timing.get('predicted_per_second') == 0 and not latency.get('stream_tokens_per_second')
    return ms > 0 and all(isinstance(rate,(int,float)) and math.isclose(rate, steps*1000/ms)
                          for rate in (timing.get('predicted_per_second'),latency.get('stream_tokens_per_second')))


def rates(times):
    prompt = sum(t['prompt_n'] for t in times)
    steps = sum(max(t['predicted_n']-1,0) for t in times)
    ms = sum(t['prompt_ms'] for t in times)
    gen = sum(t['predicted_ms'] for t in times if t['predicted_n']>1)
    return dict(prompt_tokens=prompt,decode_steps=steps,
                prompt_tps=prompt*1000/ms if ms else None,
                generation_tps=steps*1000/gen if gen else None)


def answer_budget(payload):
    # Inkling may consume a whole short completion on reasoning even at
    # effort "none". Request its documented close only in answer-only tests.
    if payload['model']=='inkling-2-mini':
        payload['thinking_token_budget']=0
    return payload


def streaming(url,model_id=MODEL_ID,*,strict=False):
    payload = dict(model=model_id,messages=[{'role':'user','content':'Reply with only OK'}],
                   max_tokens=6,temperature=0,stream=True)
    chunks = []
    if model_id=='inkling-2-mini':
        payload['max_tokens']=24
    if strict:
        payload['stream_options']=dict(include_usage=True)
    with request(url,answer_budget(payload)) as res:
        if strict:
            from fidelity import join_stream
            reply=join_stream(res.read().decode('utf-8'),model_id)
            msg=reply['choices'][0]['message']
            if (msg['role']!='assistant' or msg.get('tool_calls') or
                    reply['choices'][0]['finish_reason']!='stop' or not msg['content']):
                raise RuntimeError('unexpected streaming completion')
            return msg['content']
        for line in res:
            if not line.startswith(b'data: '):
                continue
            if line.strip()==b'data: [DONE]':
                if not chunks:
                    raise RuntimeError('empty SSE')
                return ''.join(chunks)
            for item in json.loads(line[6:]).get('choices',[]):
                token = item['delta'].get('content')
                if token:
                    chunks.append(token)
    raise RuntimeError('incomplete SSE stream')


def tool_test(url,model_id=MODEL_ID,*,strict=False):
    schema = {'type':'function','function':{'name':'lookup','description':'Look up a file by name',
              'parameters':{'type':'object','properties':{'filename':{'type':'string'}},'required':['filename']}}}
    payload = dict(model=model_id,temperature=0,max_tokens=80,tools=[schema],tool_choice='required',
                   messages=[{'role':'user','content':'Call lookup for main.cpp'}])
    reply=call(url,answer_budget(payload))
    msg = reply['choices'][0]['message']
    try:
        item=msg['tool_calls'][0]
        fn = item['function']
        if strict:
            from fidelity import strict_json
            choice,=reply['choices']
            passed=('error' not in reply and reply['model']==model_id and choice['index']==0
                    and choice['finish_reason']=='tool_calls' and msg['role']=='assistant'
                    and len(msg['tool_calls'])==1 and item['type']=='function'
                    and isinstance(item['id'],str) and bool(item['id'].strip())
                    and fn['name']=='lookup' and strict_json(fn['arguments'])=={'filename':'main.cpp'})
        else:
            passed = fn['name']=='lookup' and json.loads(fn['arguments'])=={'filename':'main.cpp'}
    except (KeyError,TypeError,IndexError,ValueError):
        passed = False
    return {'pass':passed,'message':msg}


def coverage(stats):
    # The upstream graph crops layer 39 after attention for prompt rows whose
    # logits are not requested. Every remaining FFN row must route eight experts.
    n, remainder = divmod(stats['engram_rows'],16)
    rows = stats['layer_rows']
    # With a recurrent verifier the server can skip the two-token startup
    # probe. In this case the draft hookup emits a measured empty baseline.
    if n==0 and not remainder and rows==[0]*40 and stats['requests']==0:
        return
    if (not n or remainder or len(rows)!=40 or rows[:39]!=[n]*39
            or not 0<rows[-1]<=n or stats['requests']!=8*sum(rows)):
        raise RuntimeError(f'incomplete MoE or Engram coverage: {stats}')
    if 'paired_rows' in stats and (
            not 0<=stats['paired_rows']<=stats['pair_attempts']<=sum(rows)
            or stats['combined_rows']+stats['pipelined_rows']+stats['paired_rows']>sum(rows)
            or stats['cache_bytes']>stats['capacity_bytes']):
        raise RuntimeError(f'invalid GPU route or cache accounting: {stats}')


def counters(before,after,seconds):
    diff = {key:after[key]-before[key] for key in (
        'requests','ready_hits','inflight_hits','predictions','predictions_used',
        'expert_bytes_issued','engram_bytes','token_bytes','engram_rows',
        'process_read_bytes','io_busy_s','route_wait_s','moe_compute_s','system_swapout_pages')}
    for key in ('combined_rows','pipelined_rows','pair_attempts','paired_rows',
                'planned_layers','planned_rows','queue_flushes','batch_handoffs','batch_handoff_rows'):
        if key in after:
            diff[key]=after[key]-before[key]
    logical = sum(diff[k] for k in ('expert_bytes_issued','engram_bytes','token_bytes'))
    diff.update(ready_hit_ratio=diff['ready_hits']/diff['requests'],
                requested_GB_per_io_busy_s=logical/1e9/diff['io_busy_s'] if diff['io_busy_s'] else None,
                process_read_GB_per_wall_s=diff['process_read_bytes']/1e9/seconds)
    return diff


def resources(stats):
    if not stats or 'cpu_us' not in stats[0]:
        return {}
    return dict(min_reclaimable_bytes=min(s['reclaimable_bytes'] for s in stats),
                max_thermal_state=max(s['thermal_state'] for s in stats),
                peak_metal_allocated_bytes=max(s['peak_metal_allocated_bytes'] for s in stats),
                peak_system_wired_bytes=max(s['system_wired_bytes'] for s in stats),
                system_swap_change_bytes=stats[-1]['system_swap_used_bytes']-stats[0]['system_swap_used_bytes'],
                max_task_swapins=max(s['task_ledger_swapins'] for s in stats),
                max_system_swapout_pages=max(s['system_swapout_pages'] for s in stats))


def draft_metrics(timing, decode, cycles):
    # Each verification includes the anchor. Rejected rows count towards SSD
    # and compute, never throughput. A serial fallback also consumes one cycle.
    proposed = timing.get('draft_n',0)
    accepted = timing.get('draft_n_accepted',0)
    steps = timing['predicted_n'] - 1
    rows = steps + proposed - accepted
    if (not 0 <= accepted <= proposed or cycles < 1 or cycles+accepted != steps
            or decode['engram_rows'] != rows*16 or decode['requests'] != rows*320):
        raise RuntimeError(f'inconsistent verification rows, cycles or acceptance: {timing}, {cycles}, {decode}')
    return dict(proposed=proposed,accepted=accepted,rejected=proposed-accepted,
                acceptance=accepted/proposed if proposed else None,
                target_rows=rows,cycles=cycles,emitted=steps,
                committed_per_cycle=steps/cycles,cycle_ms=timing['predicted_ms']/cycles)


def execute(a):
    base = 'http://127.0.0.1:'+str(a.port)
    url = base+'/v1/chat/completions'
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(('127.0.0.1',a.port))
        sock.listen()
    cmd,env = command(a,True)
    out = a.out
    out.parent.mkdir(parents=True,exist_ok=True)
    log = out.with_suffix('.log')
    settings = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    data = dict(settings=settings,completed=False,runs=[],answers=[],
                engram='complete')
    def save():
        tmp = out.with_suffix('.partial')
        tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
        os.replace(tmp,out)
    started = time.perf_counter()
    with log.open('w') as f:
        proc = subprocess.Popen(cmd,env=env,stdout=f,stderr=f)
    try:
        wait_for_server(proc,base,log)
        data['startup_s'] = time.perf_counter()-started
        # The server evaluates the chat template with two tokens before ready.
        # Keep those counters for accounting, outside the timed requests.
        initial = before = data['startup_counters'] = snapshot(log)[-1]
        coverage(initial)
        for i in range(a.repeat):
            t = time.perf_counter()
            result = call(url,dict(model=MODEL_ID,temperature=0,seed=42,max_tokens=a.tokens,
                                   messages=[{'role':'user','content':SPEED}]))
            wall = time.perf_counter()-t
            stats = snapshot(log)
            last = stats[-1]
            coverage(last)
            timing = result['timings']
            msg = result['choices'][0]['message']
            if not msg.get('content') or timing['predicted_n']<2:
                raise RuntimeError('no usable decode sample: '+str(result))
            prompt_rows = before['engram_rows'] + timing['prompt_n']*16
            rejected = timing.get('draft_n',0)-timing.get('draft_n_accepted',0) if a.dflash2 else 0
            if timing['cache_n'] or last['engram_rows']!=prompt_rows+(timing['predicted_n']-1+rejected)*16:
                raise RuntimeError('prompt cache reuse or unexpected row counts')
            boundary = next(s for s in stats if s['engram_rows']==prompt_rows)
            coverage(boundary)
            row = dict(timings=timing,wall_s=wall,output=msg['content'],cumulative=last,
                       prompt=counters(before,boundary,timing['prompt_ms']/1000),
                       decode=counters(boundary,last,timing['predicted_ms']/1000))
            if 'cpu_us' in before:
                row['cpu_pct'] = (last['cpu_us']-before['cpu_us'])/wall/1e4
            if a.dflash2:
                cycles = sum(s['engram_rows']>prompt_rows for s in stats)
                row['speculative'] = draft_metrics(timing,row['decode'],cycles)
            before = last
            data['runs'].append(row)
            print('speed',i+1,rates([timing]),flush=True)
            save()
        data['speed'] = rates([r['timings'] for r in data['runs']])
        if a.dflash2:
            rows = [r['speculative'] for r in data['runs']]
            spec = {k:sum(r[k] for r in rows) for k in ('proposed','accepted','rejected','target_rows','cycles','emitted')}
            if not spec['proposed']:
                raise RuntimeError('DFlash2 was requested but no draft was verified')
            spec['acceptance'] = spec['accepted']/spec['proposed']
            spec['committed_per_cycle'] = spec['emitted']/spec['cycles']
            spec['cycle_ms'] = sum(r['timings']['predicted_ms'] for r in data['runs'])/spec['cycles']
            data['speculative'] = spec
            print('DFlash2',spec,flush=True)
        data['speed_prompt'] = SPEED
        data['speed_counters'] = counters(initial,last,sum(r['wall_s'] for r in data['runs']))
        data['coverage_tokens'] = data['speed_counters']['engram_rows']//16
        if not a.speed_only:
            cases = list(CASES)
            if a.extended:
                cases.extend(json.loads((ROOT/'tests/extended.json').read_text()))
            for prompt,answer in cases:
                result = call(url,dict(model=MODEL_ID,temperature=0,max_tokens=16,seed=42,
                                       messages=[{'role':'user','content':prompt}]))
                content = result['choices'][0]['message'].get('content') or ''
                passed = content.strip().casefold()==answer.casefold()
                data['answers'].append(dict(prompt=prompt,expected=answer,actual=content,passed=passed))
                save()
            data['exact_matches'] = sum(r['passed'] for r in data['answers'])
            data['sse_output'] = streaming(url)
            data['tool_call'] = tool_test(url)
        stats=snapshot(log)
        data['resources']=resources(stats)
        if a.dflash2:
            markers=log.read_text(errors='replace')
            data['shared_scratch_active']='Q4_SHARE_SCRATCH: sharing MTL0 compute chunks' in markers
            data['draft_device_features']='DFlash target features via device buffer' in markers
        data['final'] = stats[-1]
        coverage(data['final'])
        data['within_budget'] = max(data['final']['peak_footprint_bytes'],data['final']['peak_rss_bytes'])<=a.memory_mib*2**20
        data['completed'] = True
        save()
        print(out,data['speed'],'budget',data['within_budget'],'exact',data.get('exact_matches'),flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__=='__main__':
    p = parser()
    p.set_defaults(port=18089)
    p.add_argument('--out',type=Path,default=ROOT/'results/latest.json')
    p.add_argument('--tokens',type=int,default=32)
    p.add_argument('--repeat',type=int,default=2)
    p.add_argument('--speed-only',action='store_true')
    p.add_argument('--extended',action='store_true',help='run 18 additional short-answer cases')
    a = p.parse_args()
    if a.speed_only and a.extended:
        p.error('--extended requires answer tests')
    if not 2<=a.tokens<=a.ctx-64 or not 1<=a.repeat<=100 or a.out.suffix!='.json':
        p.error('check --repeat, --tokens and --out (.json)')
    execute(a)
