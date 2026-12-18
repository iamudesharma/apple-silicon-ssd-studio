"""Compare native --workloads and upstream --suite using only emitted decode steps."""
import argparse
import ast
import json
from pathlib import Path
import re

from bench import CASES, ROOT, WORKLOADS, worker_log_counts
from compare import check


def check_python(text):
    """Recognize the reference algorithm and validate literal examples without running generated code."""
    blocks = re.findall(r'```python\s+(.*?)```', text, re.S)
    expected = ast.parse("""seen = set()
result = []
for string in strings:
    if string not in seen:
        seen.add(string)
        result.append(string)
return result""")
    match = False
    examples = []
    for code in blocks:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == 'deduplicate':
                body = node.body[1:] if ast.get_docstring(node) else node.body
                clean = [ast.Assign(targets=[x.target], value=x.value)
                         if isinstance(x, ast.AnnAssign) and x.value else x for x in body]
                match = (ast.dump(ast.Module(body=clean, type_ignores=[])) == ast.dump(expected)
                         and [x.arg for x in node.args.args] == ['strings'] and not node.decorator_list)
            if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
                t = node.test
                if (len(t.ops)!=1 or not isinstance(t.ops[0],ast.Eq) or not isinstance(t.left,ast.Call)
                        or not isinstance(t.left.func,ast.Name) or t.left.func.id!='deduplicate'
                        or len(t.left.args)!=1 or t.left.keywords):
                    continue
                try:
                    values = ast.literal_eval(t.left.args[0])
                    answer = ast.literal_eval(t.comparators[0])
                except (TypeError, ValueError):
                    continue
                if isinstance(values,list) and all(isinstance(x,str) for x in values):
                    examples.append(list(dict.fromkeys(values))==answer)
    return dict(reference_loop=match, literal_tests=len(examples), correct_expected_values=sum(examples))


def delta(a, b, key):
    return b[key]-a[key]


def expert_host_steps(runs):
    """Timing between adjacent command buffers, including expert management and reads."""
    pairs=[(r['before']['streamed_experts']['decode'].get('host_steps'),
            r['after']['streamed_experts']['decode'].get('host_steps')) for r in runs]
    if not pairs or not all(a and b for a,b in pairs):
        return None
    emitted=sum(r['speed']['decode_steps'] for r in runs)
    def per_step(name,field):
        changes=[delta(a[name],b[name],field) for a,b in pairs]
        check(min(changes)>=0,'expert timing counter reset')
        return sum(changes)/emitted
    return dict(count=per_step('work_ms','samples'),
                pickup_ms=per_step('pickup_ms','total'),
                work_ms=per_step('work_ms','total'),
                resume_ms=per_step('resume_ms','total'))


def summarize(data):
    peer = 'metal_cap_M' in data
    check(data['completed'] and 'guard' not in data and not data.get('engine_restarts'), 'incomplete or interrupted run')
    results = {}
    prompts = {name:(text, n) for name,text,n in WORKLOADS}
    for row in data['runs']:
        label = row['label' if peer else 'name']
        if label not in prompts:
            continue
        check(label not in results, 'duplicate workload')
        payload = row['payload']
        text, limit = prompts[label]
        check(payload['messages'] == [dict(role='user',content=text)] and payload['seed']==42
              and payload['temperature']==0 and payload['max_tokens']==limit, 'workload changed')
        t = (row['response'] if peer else row)['timings']
        speed = row['speed']
        n = speed['decode_steps']
        wall = row['wall_s']
        check(t['cache_n']==0 and 0<n==t['predicted_n']-1 and t['predicted_n']<=limit and t['predicted_ms']>0,
              f'{label} missing decode steps, prefix reused or invalid timings')
        check(abs(n*1000/t['predicted_ms']-speed['generation_tps'])<0.01, 'inconsistent decode throughput')
        finish = row['response']['choices'][0].get('finish_reason') if peer else row.get('finish_reason')
        stats = dict(**speed,output_tokens=t['predicted_n'],wall_s=wall,finish_reason=finish,
                     end_to_end_tps=t['predicted_n']/wall)
        if peer:
            metrics = row['response']['metrics']
            spec = metrics['speculation']
            check(metrics['cache']['deduplicated_tokens']==0, 'duplicate cached prompt')
            stats['ttft_ms'] = metrics['request_latency']['ttft_ms']
            if 'cpu_pct' in row:
                stats['cpu_pct'] = row['cpu_pct']
            before, after = row['before'], row['after']
            a,b = [s['streamed_experts']['decode'] for s in (before,after)]
            routed = delta(a,b,'routed')
            read = delta(a,b,'read')
            stats['expert_hits_fraction'] = 1-read/routed if routed else None
            stats['decode_expert_bytes'] = delta(a,b,'read_bytes')
            stats['decode_gpu_ms_per_step'] = delta(before['model_timing']['decode'],
                                                   after['model_timing']['decode'],'total_gpu_ms')/n
            if 'process_disk_bytes' in before and 'process_disk_bytes' in after:
                x,y = before['process_disk_bytes'],after['process_disk_bytes']
                stats['process_read_GB_per_s'] = (sum(y.values())-sum(x.values()))/1e9/wall if x.keys()==y.keys() else None
            cycles = spec['cycles']
            proposed, accepted = spec['drafted_tokens'], spec['accepted_draft_tokens']
        else:
            stats.update(ttft_ms=row['ttft_s']*1000,expert_hits_fraction=row['decode']['ready_hit_ratio'],
                         decode_expert_bytes=row['decode']['expert_bytes_issued'],
                         decode_route_wait_ms_per_step=row['decode']['route_wait_s']*1000/n,
                         cpu_pct=row.get('cpu_pct'),
                         process_read_GB_per_s=sum(row[phase]['process_read_bytes'] for phase in ('prompt','decode'))/1e9/wall)
            spec = row.get('speculative',{})
            cycles = spec.get('cycles',n)
            proposed, accepted = spec.get('proposed',0), spec.get('accepted',0)
        # The peer only counts decode cycles with at least one proposal.
        # Use the same anchor + accepted convention as server/diagnostics.py.
        # Serial fallback steps still contribute to the timed generation rate.
        stats.update(cycles=cycles, proposed=proposed, accepted=accepted,
                     acceptance=accepted/proposed if proposed else None,
                     emitted_per_cycle=(accepted+cycles if peer else n)/cycles if cycles else None)
        if label == 'sustained':
            text = row['response']['choices'][0]['message']['content'] if peer else row['output']
            stats['code_check'] = check_python(text)
        results[label] = stats
    check(bool(results),'no workload rows')
    return results


def compare(data, peer):
    a,b = summarize(data),summarize(peer)
    out = {}
    for label in a.keys() & b.keys():
        native = next(x for x in data['runs'] if x['name']==label)
        other = next(x for x in peer['runs'] if x['label']==label)
        response = other['response']['choices'][0]['message']['content']
        out[label] = dict(input_length_matches=a[label]['prompt_tokens']==b[label]['prompt_tokens'],
                          identical_text=native['output']==response)
    return dict(native=a,peer=b,comparison=out)


def pooled(data):
    rows = summarize(data)
    check(set(rows)=={x[0] for x in WORKLOADS},'expected all seven generation cases')
    steps = sum(row['decode_steps'] for row in rows.values())
    total = sum(row['output_tokens'] for row in rows.values())
    seconds = sum(row['decode_steps']/row['generation_tps'] for row in rows.values())
    wall = sum(row['wall_s'] for row in rows.values())
    cycles = sum(row['cycles'] for row in rows.values())
    proposals = sum(row['proposed'] for row in rows.values())
    accepted = sum(row['accepted'] for row in rows.values())
    tokens = sum(row['prompt_tokens'] for row in rows.values())
    prefill = sum(row['prompt_tokens']/row['prompt_tps'] for row in rows.values())
    peer = 'metal_cap_M' in data
    result = dict(decode_steps=steps,output_tokens=total,decode_s=seconds,wall_s=wall,
                  prompt_tokens=tokens,pooled_prompt_tps=tokens/prefill,
                  pooled_generation_tps=steps/seconds,pooled_end_to_end_tps=total/wall,
                  length_limited=[name for name,row in rows.items() if row['finish_reason']=='length'],
                  emitted_per_cycle=(accepted+cycles if peer else steps)/cycles if cycles else None,
                  cycles=cycles,accepted=accepted,proposed=proposals,
                  acceptance=accepted/proposals if proposals else None,
                  code_check=rows['sustained']['code_check'])
    for measurement in ('cpu_pct','process_read_GB_per_s'):
        if all(r.get(measurement) is not None for r in rows.values()):
            result[measurement]=sum(r[measurement]*r['wall_s'] for r in rows.values())/wall
    if peer:
        cases=CASES+json.loads((ROOT/'tests/extended.json').read_text())
        check(len(data['answers'])==len(cases)==24,'incomplete accuracy tests')
        for row,(prompt,expected) in zip(data['answers'],cases):
            check((row['prompt'],row['expected'])==(prompt,expected),'accuracy test changed')
            correct=row['actual'].strip().casefold()==expected.casefold()
            check(row['passed'] is correct,'invalid exact match')
        check(data['exact_matches']==sum(x['passed'] for x in data['answers']),'invalid exact score')
        # Legacy captures were all taken on the same 16 KiB-page M1 Pro.
        page_size=data.get('page_size',16384)
        after=[r['after'] for r in data['runs'] if r['label'] in rows]
        before=[r['before'] for r in data['runs'] if r['label'] in rows]
        def decode_counter(key):
            return sum(delta(a['streamed_experts']['decode'],b['streamed_experts']['decode'],key)
                       for a,b in zip(before,after))
        result.update(ctx=data['ctx'],
                      expert_host_per_decode_step=expert_host_steps([r for r in data['runs'] if r['label'] in rows]),
                      decode_expert_hits_fraction=1-decode_counter('read')/decode_counter('routed'),
                      decode_gpu_ms_per_step=sum(r['decode_gpu_ms_per_step']*r['decode_steps']
                                                 for r in rows.values())/steps,
                      metal_limit_bytes=data['status']['memory_plan']['budget']['configured_memory_limit_bytes'],
                      expert_slots=data['status']['streamed_experts']['slots'],
                      pressure_after=[s['memory_pressure'] for s in after],
                      thermal_after=[s['thermal_state'] for s in after],
                      min_headroom_mib=min(data['headroom_mib']),
                      system_wired_peak_bytes=page_size*max(s['Pages wired down'] for s in data['vm_pages']),
                      system_compressor_peak_bytes=page_size*max(s['Pages occupied by compressor'] for s in data['vm_pages']),
                      footprint_bytes=data['peaks']['footprint_bytes'],
                      sum_lifetime_peak_bytes=data['peaks']['sum_lifetime_peak_bytes'],
                      rss_bytes=data['peaks']['rss_bytes'],
                      peak_metal_bytes=data['status']['memory_actual']['peak_bytes'],
                      swapout_pages=data['vm_pages'][-1]['Swapouts']-data['vm_pages'][0]['Swapouts'],
                      exact_answers=data['exact_matches'],base_exact=sum(x['passed'] for x in data['answers'][:6]),
                      tool_passed=data['tool_call']['pass'],sse_passed=data['sse_output'].strip()=='OK')
    return result


def validated(path):
    capture=json.loads(path.read_text())
    log=path.with_suffix('.log')
    if 'metal_cap_M' in capture:
        check(log.is_file(), f'{path} missing peer log')
        check(not any(worker_log_counts(log).values()), f'{path} engine restart or retry')
    return capture


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture',type=Path)
    p.add_argument('peer',type=Path,nargs='?')
    p.add_argument('--pooled',action='store_true',help='pool all seven cases in a single capture')
    args = p.parse_args()
    if args.peer and args.pooled:
        p.error('use one capture with --pooled')
    first = validated(args.capture)
    report = compare(first,validated(args.peer)) if args.peer else (pooled if args.pooled else summarize)(first)
    print(json.dumps(report,indent=2,sort_keys=True))
