"""Report actual prompt size, retrieval or code review and time to first token."""
import argparse
import json
from pathlib import Path

from compare import check
from context_bench import CODE, POLICY_NUMBERS
from workload_report import validated


def report(path):
    capture=validated(path)
    check(capture.get('completed') and not capture.get('guard'),f'incomplete capture {path}')
    peer='metal_cap_M' in capture
    lengths=capture['context_lengths'] if peer else capture['settings']['context_lengths']
    check(bool(lengths),'missing context lengths')
    rows={}
    for record in capture['runs']:
        name=record.get('label') if peer else record.get('name')
        if not name.startswith('context_'):
            continue
        check(name not in rows,'duplicate context case')
        prompt=record['payload']
        response=record['response'] if peer else record
        timing=response['timings']
        check(record['planned_tokens']==timing['prompt_n'] and not timing['cache_n'],'size or reuse mismatch')
        check(0<timing['predicted_n']<=prompt['max_tokens'],'missing answer or output length mismatch')
        if peer:
            check(not response['metrics']['cache']['deduplicated_tokens'],'prompt deduplication detected')
            text=response['choices'][0]['message']['content']
            ttft=response['metrics']['request_latency']['ttft_ms']/1000
            a,b=record['before'],record['after']
            reads=sum(b['process_disk_bytes'].values())-sum(a['process_disk_bytes'].values())
            if a['process_disk_bytes'].keys()!=b['process_disk_bytes'].keys():
                reads=None
            gpu_ms=b['model_timing']['prefill']['total_gpu_ms']-a['model_timing']['prefill']['total_gpu_ms']
        else:
            text=record['output']
            ttft=record['ttft_s']
            reads=sum(record.get(phase,{}).get('process_read_bytes',0) for phase in ('prompt','decode'))
            gpu_ms=None
        rows[name]=dict(input_tokens=timing['prompt_n'],output_tokens=timing['predicted_n'],
                        exact=text.strip()==CODE,ttft_s=ttft,wall_s=record['wall_s'],
                        prompt_tps=record['speed']['prompt_tps'],short_answer_tps=record['speed']['generation_tps'],
                        cpu_pct=record.get('cpu_pct'),prefill_gpu_ms=gpu_ms,
                        process_read_GB_per_wall_s=reads/1e9/record['wall_s'] if reads is not None else None)
        if capture.get('source_review'):
            item=rows[name]
            spec=response['metrics']['speculation']
            accepted,proposed=spec['accepted_draft_tokens'],spec['drafted_tokens']
            cycles=spec['cycles']
            n=record['speed']['decode_steps']
            check(0<n==timing['predicted_n']-1,'invalid decode steps')
            check(abs(n*1000/timing['predicted_ms']-item['short_answer_tps'])<.01,'invalid reported speed')
            x,y=(s['streamed_experts']['decode'] for s in (a,b))
            gpu=(b['model_timing']['decode']['total_gpu_ms']-a['model_timing']['decode']['total_gpu_ms'])
            first=text.strip().partition('\n')[0]
            item.update(first_line=first,exact=first.replace(' ','')==POLICY_NUMBERS,
                        generation_tps=item.pop('short_answer_tps'),decode_steps=n,
                        finish_reason=response['choices'][0]['finish_reason'],gpu_ms_per_step=gpu/n,
                        acceptance=accepted/proposed if proposed else None,
                        tokens_per_draft_cycle=1+accepted/cycles if cycles else None,
                        expert_hits_fraction=1-(y['read']-x['read'])/(y['routed']-x['routed']))
            check(record['exact_retrieval']==item['exact'],'source review mismatch')
    check(list(rows)==[f'context_{n}' for n in lengths],'context coverage mismatch')
    if peer:
        peaks=capture['peaks']
        budget=capture['status']['memory_plan']['budget']
        peaks=dict(footprint_bytes=peaks['footprint_bytes'],rss_bytes=peaks['rss_bytes'],
                   sum_lifetime_peak_bytes=peaks['sum_lifetime_peak_bytes'],
                   metal_bytes=capture['status']['memory_actual']['peak_bytes'],
                   metal_limit_bytes=budget['configured_memory_limit_bytes'],
                   host_swapout_pages=capture['vm_pages'][-1]['Swapouts']-capture['vm_pages'][0]['Swapouts'])
    else:
        peaks=dict(footprint_bytes=capture['final']['peak_footprint_bytes'],
                   rss_bytes=capture['final']['peak_rss_bytes'],metal_bytes=capture['resources']['peak_metal_allocated_bytes'],
                   host_swapout_pages=capture['resources']['max_system_swapout_pages'])
    return dict(path=str(path),peaks=peaks,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('captures',nargs='+',type=Path)
    args=p.parse_args()
    print(json.dumps([report(path) for path in args.captures],indent=2))
