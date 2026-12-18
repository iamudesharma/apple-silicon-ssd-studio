"""Validate measured DFlash2 runs against the matching serial workload."""
import argparse
import json
from pathlib import Path

from bench import resources, snapshot
from compare import check, verify
from profile_report import records


def validate(path, baseline):
    d, summary = verify(path)
    ref,_ = verify(baseline)
    opts = d['settings']
    check(d['within_budget'] and max(summary['peak_rss_bytes'],summary['peak_footprint_bytes'])
          <= opts['memory_mib']*2**20 <= 13_000_000_000, f'{path} exceeds memory cap')
    for key in ['ctx','readers','prefetch','backend','batch','tokens','repeat','speed_only','extended']:
        check(opts[key]==ref['settings'][key], f'{path} changed {key}')
    check(d['speed_prompt']==ref['speed_prompt'] and Path(opts['model']).name==Path(ref['settings']['model']).name,
          f'{path} changed prompt or checkpoint')
    steps = d['speed']['decode_steps']
    elapsed = sum(r['timings']['predicted_ms'] for r in d['runs'])
    inputs = d['speed_counters']
    matches = [a['output']==b['output'] for a,b in zip(d['runs'],ref['runs'],strict=True)]
    answers = [i for i,(a,b) in enumerate(zip(d['answers'],ref['answers'],strict=True)) if a!=b]
    log = path.with_suffix('.log')
    details = resources(snapshot(log))
    if 'resources' in d:
        check(d['resources']==details, f'{path} telemetry changed')
    results = dict(path=str(path),baseline=str(baseline),summary=summary,resources=details,
                   profile=opts.get('resolved_memory_profile'),memory_mib=opts['memory_mib'],
                   cache_mib=opts['cache_mib'],peak_slot_bytes=d['final']['peak_cache_bytes'],
                   peak_compressed_bytes=d['final']['peak_compressed_bytes'],
                   prompt_tps=d['speed']['prompt_tps'],generation_tps=steps*1000/elapsed,
                   ready=inputs['ready_hit_ratio'],requested_GB_per_busy_s=inputs['requested_GB_per_io_busy_s'],
                   process_GB_per_wall_s=inputs['process_read_GB_per_wall_s'],
                   route_ms=sum(r['decode']['route_wait_s'] for r in d['runs'])*1000/steps,
                   speed_text_matches=matches,changed_answers=answers,
                   exact=d.get('exact_matches'),task_swapins=summary['max_task_swapins'])
    if not opts['speed_only']:
        results.update(sse_ok=d['sse_output'].strip()=='OK',tool_ok=d['tool_call']['pass'])
    if opts.get('dflash2'):
        agg=d['speculative']
        for key in ('cycles','accepted','proposed','target_rows','rejected','emitted'):
            check(agg[key]==sum(r['speculative'][key] for r in d['runs']), f'{path} aggregate {key}')
        check(agg['emitted']==steps and agg['proposed']>0 and
              agg['acceptance']==agg['accepted']/agg['proposed'] and
              agg['committed_per_cycle']==steps/agg['cycles'] and
              agg['cycle_ms']==elapsed/agg['cycles'], f'{path} inconsistent aggregate')
        results.update(speculative=agg,shared_scratch=d.get('shared_scratch_active'),
                       verify_mv=opts.get('verify_mv'),draft_width=opts['draft_width'])
        if opts['profile']:
            check(opts['repeat']==1 and opts['speed_only'],'one profile at a time')
            graphs=records(log)
            boundary=next(j for j,g in enumerate(graphs) if g['moe_calls'] and
                          g['tokens']==d['speed']['prompt_tokens'])
            graphs=graphs[boundary+1:]
            target=[g for g in graphs if g['moe_calls']]
            draft=[g for g in graphs if not g['moe_calls']]
            check(len(target)==agg['cycles'] and sum(g['tokens'] for g in target)==agg['target_rows']
                  and all(g['moe_calls']==40*g['tokens'] and g['fences']+g['paired']>=41 for g in target),
                  'missing verifier step or expert')
            check(sum(g['fences'] for g in target)>0 and draft,'missing graph profile')
            results['profile_per_emitted_token']=dict(
                target_graph_ms=sum(g['graph_gpu'] for g in target)/steps,
                expert_ms=sum(g['moe_gpu'] for g in target)/steps,
                draft_graph_ms=sum(g['graph_gpu'] for g in draft)/steps,
                target_syncs=sum(g['fences'] for g in target)/steps,
                draft_syncs=sum(g['fences'] for g in draft)/steps,
                graph_wait_ms=sum(g['wait'] for g in graphs)/steps,
                step_ms=elapsed/steps)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline',type=Path)
    p.add_argument('files',type=Path,nargs='+')
    args=p.parse_args()
    print(json.dumps([validate(path,args.baseline/path.name if args.baseline.is_dir() else args.baseline)
                      for path in args.files],indent=2))
