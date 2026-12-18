"""Validate the matched Qwen4 runs before reporting speed changes."""
import argparse
import json
from pathlib import Path

from bench import coverage, rates, snapshot, draft_metrics

RUNS = ('cpu-6144', 'demand-6144', 'extended', 'default', 'longer')
SETTINGS = ('memory_mib', 'cache_mib', 'ctx', 'readers', 'prefetch', 'backend',
            'batch', 'tokens', 'repeat', 'speed_only', 'extended', 'profile')


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(path):
    data = json.loads(path.read_text())
    settings = data['settings']
    check(data['completed'] and len(data['runs']) == settings['repeat'], f'{path} incomplete')
    check(data['speed'] == rates([r['timings'] for r in data['runs']]), f'{path} speed mismatch')
    counters = [data['startup_counters'], data['final']]
    for r in data['runs']:
        t = r['timings']
        check(t['cache_n'] == 0 and t['predicted_n'] == settings['tokens'], f'{path} length or reuse')
        if settings.get('dflash2'):
            spec=r['speculative']
            check(spec==draft_metrics(t,r['decode'],spec['cycles']),f'{path} speculative statistics')
        else:
            check(r['decode']['requests'] == 320*(t['predicted_n']-1), f'{path} incomplete decode')
        if not settings.get('dflash2') and 'paired_rows' in r['decode'] and settings['backend']=='metal' and settings['handoff']:
            d = r['decode']
            check(0 <= d['paired_rows'] <= d['pair_attempts'] <= 39*(t['predicted_n']-1),
                  f'{path} invalid continuation counts')
            check((d['combined_rows']+d['paired_rows'])*8 == d['requests'] and not d['pipelined_rows'],
                  f'{path} incomplete direct or paired decode')
            check(settings['pair'] or d['pair_attempts']==0, f'{path} unexpected pairing')
        counters.append(r['cumulative'])
    log = path.with_suffix('.log')
    trace = snapshot(log) if log.is_file() else []
    if trace:
        check(trace[-1] == data['final'], f'{path} final counters differ from log')
    for stats in counters + trace:
        coverage(stats)
    final = data['final']
    return data, dict(
        snapshots=len(trace),
        peak_footprint_bytes=final['peak_footprint_bytes'], peak_rss_bytes=final['peak_rss_bytes'],
        max_system_swapout_pages=max(s['system_swapout_pages'] for s in counters + trace),
        max_task_swapins=max(s['task_ledger_swapins'] for s in counters + trace))


def projection_tests(current):
    """Validate the local projection benchmarks independently of model text."""
    def records(file):
        return [json.loads(line) for line in (current/file).read_text().splitlines()]
    pairs=records('projections.jsonl')
    check([p['layer'] for p in pairs]==[0,28,36], 'missing expert format')
    for p in pairs:
        check(p['bitwise_equal'] and p['samples_each']==64 and p['outputs_checked']==68*2048
              and min(p['old_gpu_ms'],p['new_gpu_ms'])>0, 'expert output or timing failure')
    widths=records('rows.jsonl')
    groups=records('dense.jsonl')
    check(len(widths)==len({r['matrix'] for r in widths})==9 and
          len(groups)==len({r['matrix'] for r in groups})==4, 'missing dense samples')
    for r in widths+groups:
        check(r['samples']==12 and r['bitwise_equal'] and min(r['median_gpu_ms'].values())>0,
              'dense output or timing failure')
    check(all({'prior','1','2','4'}==set(r['median_gpu_ms']) for r in widths), 'missing row variant')
    check(all({'1','2','4','8','16'} <= set(r['median_gpu_ms']) for r in groups),
          'missing SIMD group variant')
    check(any('quad' in r['median_gpu_ms'] and r['cols']==256 and r['rows']==8192
              for r in groups), 'missing mixer')
    replay=records('replay-final.jsonl')
    check(len(replay)==3 and replay[0]['ready_hits']==0 and replay[0]['logical_bytes']>0 and
          replay[-1]['moe_layers']==40 and replay[-1]['max_relative_l2']<1e-5 and
          replay[1]['ready_hits']==320 and replay[1]['logical_bytes']==0, 'expert replay failed')
    delta=records('delta.jsonl')
    check([r['tokens'] for r in delta]==[1,17,64] and
          all(r['heads']==32 and r['values']==4096*(128+r['tokens']) and
              0<=r['max_abs']<1e-5 for r in delta), 'Gated DeltaNet check failed')
    return dict(expert_outputs_checked=sum(p['outputs_checked'] for p in pairs),
                dense_matrices=len(set(r['matrix'] for r in widths+groups)),
                delta_max_abs=max(r['max_abs'] for r in delta),
                warm_replay_ms=1000*replay[1]['seconds'],max_relative_l2=replay[-1]['max_relative_l2'])


def compare(baseline, current):
    result = {}
    projected = shared_projection = False
    norm = down = False
    for name in RUNS:
        old, _ = verify(baseline / (name + '.json'))
        new, summary = verify(current / (name + '.json'))
        a,b = old['settings'],new['settings']
        if b['backend']=='metal' and b.get('project') and b.get('tile_dense'):
            projected = True
            shared_projection |= bool(b.get('fuse_shared') and b.get('fuse_dense'))
        if b['backend']=='metal' and b.get('fuse_dense'):
            norm |= bool(b.get('fuse_norm'))
            down |= bool(b.get('fuse_down'))
        check(Path(a['model']).name == Path(b['model']).name, f'{name} checkpoint changed')
        for k in SETTINGS:
            check(a.get(k,False) == b.get(k,False), f'{name} changed {k}')
        check(old['speed_prompt'] == new['speed_prompt'], f'{name} prompt changed')
        check(old['answers'] == new['answers'], f'{name} accuracy responses changed')
        for before, after in zip(old['runs'], new['runs'], strict=True):
            check(before['timings']['prompt_n'] == after['timings']['prompt_n'], f'{name} prompt length')
            check(before['output'] == after['output'], f'{name} output changed')
        if not b['speed_only']:
            check(new['sse_output'].strip() == 'OK' and new['tool_call']['pass'], f'{name} API failure')
        peak = max(summary['peak_footprint_bytes'],summary['peak_rss_bytes'])
        check(new['within_budget'] and peak <= b['memory_mib']*2**20 and peak < 8_000_000_000,
              f'{name} peak exceeds limit')
        if b.get('dflash2'):
            summary['speculative']=new['speculative']
        if not b.get('dflash2') and b['backend']=='metal' and b.get('handoff') and 'paired_rows' in new['runs'][0]['decode']:
            steps = new['speed']['decode_steps']
            paired = sum(r['decode']['paired_rows'] for r in new['runs'])
            attempts = sum(r['decode']['pair_attempts'] for r in new['runs'])
            summary['decode_continuations'] = dict(attempts=attempts, paired=paired, fallback=attempts-paired,
                    estimated_graph_waits_per_step=41-paired/steps)
        result[name] = dict(**summary, matching_outputs=len(new['runs']), matching_answers=len(new['answers']),
                            exact_matches=new.get('exact_matches'), baseline=old['speed'], current=new['speed'],
                            generation_gain_pct=100*(new['speed']['generation_tps']/old['speed']['generation_tps']-1))
    logits = json.loads((current/'logits.json').read_text())
    check(logits['positions']==logits['top1_matches']==12 and logits['vocab']==248320 and
          logits['metal_changed_logits']==0 and logits['max_kl']<1e-3, 'logit parity failed')
    comparison=dict(runs=result, logits=logits)
    opencode = current/'opencode.json'
    if opencode.is_file():
        client = json.loads(opencode.read_text())
        check(client['passed'] and client['response'].strip() == '42' and client['tokens_processed'] > 0,
              'OpenCode check failed')
        comparison['opencode'] = client
    if projected:
        comparison['projections']=projection_tests(current)
        if shared_projection:
            shared=json.loads((current/'shared.json').read_text())
            check(shared['matrix']=='shared_swiglu' and shared['bitwise_equal'] and shared['samples_each']==64 and
                  min(shared['old_gpu_ms'],shared['new_gpu_ms'])>0, 'shared projection failed')
            comparison['shared_projection']=shared
    if norm:
        normalized=json.loads((current/'norm.json').read_text())
        check(normalized['changed']==[0]*4 and normalized['dispatches']==[5,2] and
              normalized['checked']==68*36864 and min(normalized['mean_gpu_ms'])>0,
              'decode normalization failed')
        comparison['normalization']=normalized
    if down:
        finish=json.loads((current/'finish.json').read_text())
        check(finish['matrix']=='shared_down' and finish['bitwise_equal'] and
              finish['samples_each']==64 and min(finish['old_gpu_ms'],finish['new_gpu_ms'])>0,
              'shared down projection failed')
        comparison['shared_down']=finish
    return comparison


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('current', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline,args.current),indent=2))
