"""Audit same-worker prompt records and generate the latency and cache tables."""
import argparse
import hashlib
import json
from pathlib import Path

from dual_report import delta, fmt, table
from prefix_bench import APPENDS, QUANTITIES, score
from prefix_opencode import body_hash


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def audit(data):
    """Reconstruct every appended byte. Cross-check counts from the wire and status."""
    settings = data['settings']
    cli = settings.get('prefix_opencode',False)
    check((cli or settings.get('prefix')) and settings['model']=='qwen4','wrong mode')
    rows = data['runs']
    check(len(rows) <= 4*len(settings['lengths']), 'extra requests')
    for k, row in enumerate(rows):
        i = k%4
        length = settings['lengths'][k//4]
        addition = (0, *APPENDS)[i]
        check((length,addition,QUANTITIES[i])==(row['length'],row['append'],row['qty']),'order changed')
        if not i:
            text = ''
            template = row.get('template')
        text += row['suffix']
        check(hashlib.sha256(text.encode()).hexdigest()==row['sha256'],'changed prefix')
        n = length+sum(APPENDS[:i])
        check(row['planned']==n and n+settings['output']<=settings['ctx'],'incorrect reserved positions')
        if 'correctness' not in row:
            check(not data['completed'] and k==len(rows)-1,'missing final counts')
            return
        r = row if cli else row['response']
        if cli:
            payload = {**template, **row['client_params'],
                       'messages':[*template['messages'][:-1],{'role':'user','content':text}]}
            check(body_hash(payload)==row['body_hash'],'OpenCode request changed')
            check(not row['returncode'] and 0<row['stdout_s']<=row['wall_s'],'CLI failed')
            check(0<row['forward_s']<=row['stream_visible_s']<=row['sse_done_s']<=row['wall_s'],
                  'bad SSE timestamps')
            answer = row['stdout']
        else:
            answer = r['choices'][0]['message']['content']
        check(row['correctness']==score(answer,row['qty']), 'answer score changed')
        a,b = row['before'], row['after']
        check(a['instance']['id']==b['instance']['id']==data['initial']['instance']['id'],'worker changed')
        u,t,m = r['usage'],r['timings'],r['metrics']
        cached,fresh = row['cached'],row['fresh']
        check(n==row['prompt_tokens']==u['prompt_tokens']==t['prompt_n']==fresh+cached,'prompt changed')
        check(cached==m['cache']['matched_tokens']==t['cache_n']==u['prompt_tokens_details']['cached_tokens']
              and 0<=cached<n and (i or not cached),'cache counters disagree')
        check(fresh==m['prefill']['tokens']==delta(a,b,'metrics.prefill_input_tokens'),'prefill mismatch')
        check(cached==delta(a,b,'cache.reused_tokens'),'reuse mismatch')
        check(delta(a,b,'requests.completed')==delta(a,b,'requests.submitted')==1,'request count changed')
        check(0<row['output_tokens']==t['predicted_n']==u['completion_tokens']<=settings['output'],
              'unexpected output count')
        check(t['predicted_ms']>0 and abs(1000*m['decode']['tokens']/t['predicted_ms']
                                           -row['generation_tps'])<.001, 'decode denominator changed')
        yield row, r
    if data['completed']:
        check(len(rows)==4*len(settings['lengths']) and not data.get('guard')
              and not any(data[k] for k in ('retries','transport_failures','engine_restarts')),
              'incomplete or restarted capture')


def render(paths):
    timing, resources, details, visible = [], [], [], []
    lines = ['# Same-worker prefix measurements',
             '', 'All rates are measured. The server excludes the first emission from decode. '
             'Elapsed times start at client submission. OpenCode includes launching the CLI. '
             'Each addition keeps the entire prior user message and appends new text. '
             'The input count includes the template. Replayed tokens are fresh minus the addition.']
    ok = True
    for path in paths:
        data = json.loads(path.read_text())
        mode = 'CLI' if data['settings'].get('prefix_opencode') else 'API'
        for row, response in audit(data):
            a,b = row['before'],row['after']
            label = f"{mode} {row['length']:,} +{row['append']}"
            cached,fresh = row['cached'],row['fresh']
            extra = fresh-row['append'] if row['append'] else None
            answers = row['correctness']
            answer = row['stdout'] if mode=='CLI' else response['choices'][0]['message']['content']
            format_ok = ('yes' if len(answer.strip().splitlines()) == 2 else 'no') if row['append'] else None
            timing.append([label,row['prompt_tokens'],cached,fresh,extra,row['output_tokens'],
                           fmt(row['ttft_s'],3),fmt(row.get('stream_visible_s'),3),
                           fmt(row.get('stdout_s'),3),fmt(row['wall_s'],3),
                           fmt(row['generation_tps']), 'pass' if all(answers.values()) else 'fail',format_ok])
            u = response['usage']['prompt_tokens_details']
            routed = delta(a,b,'streamed_experts.decode.routed')
            misses = delta(a,b,'streamed_experts.decode.read')
            details.append([label,u['state_source'],u['reuse_end'],delta(a,b,'cache.reused_disk_tokens'),
                            fmt(delta(a,b,'disk.spilled_kv_read_bytes'),3,1e9),
                            fmt(delta(a,b,'disk.weights_read_bytes'),3,1e9),
                            fmt(100*(1-misses/routed) if routed else None,1),
                            fmt(response['timings']['prompt_per_second']),
                            fmt(row.get('swap_before_mib')),fmt(row.get('swap_after_mib'))])
            if mode=='CLI':
                visible.append([label,fmt(row['forward_s'],3),fmt(row['stream_visible_s']-row['forward_s']-row['ttft_s'],3),
                                fmt(row['stdout_s']-row['stream_visible_s'],3),fmt(row['wall_s']-row['sse_done_s'],3),
                                row['text_matches']])
        peaks = data['peaks']
        samples = data['vm_pages']
        if samples:
            outs = delta(samples[0],samples[-1],'Swapouts')
        else:
            outs = None
        resources.append([path.name,'complete' if data['completed'] else data.get('guard') or 'incomplete',
                         fmt(peaks['footprint_bytes'],3,1e9),fmt(peaks['rss_bytes'],3,1e9),
                         fmt(max((r['after']['memory_actual']['peak_bytes'] for r in data['runs']
                                  if 'after' in r),default=None),3,1e9),
                         min((n for n in data['headroom_mib'] if n is not None),default=None),
                         fmt(outs*data['page_size'] if outs is not None else None,2,2**20)])
        ok &= data['completed']
    table(lines,'Input reuse and latency',
          ['Trial','Input','Cached','Fresh','Replay','Out','Server TTFT s','First SSE text s','CLI text s',
           'Complete s','Decode t/s','Ticket, values and fix','Only two lines'],timing)
    table(lines,'CLI delay',
          ['Trial','Launch to forward s','Server TTFT to SSE text s','SSE text to CLI text s',
           'SSE done to exit s','Same text'],visible)
    table(lines,'SSD, experts and host swap',
          ['Trial','State','Match end','Disk reuse tokens','KV read GB','Weight read GB','Expert hit %',
           'Fresh t/s','Used before MiB','Used after MiB'],details)
    table(lines,'Server process family and host',
          ['Capture','Run','Footprint GB','RSS GB','Metal GB','Min headroom MiB','System swap-outs MiB'],resources)
    lines.extend(['','Host swap use is sampled at each request boundary. The last table includes startup and '
                  'counts cumulative host swap-outs. The process peaks exclude the CLI. RSS, Metal and '
                  'physical footprint overlap. KV and weight reads are backend counters.'])
    return '\n'.join(lines)+'\n',ok


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('captures',type=Path,nargs='+')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    report,complete=render(args.captures)
    if args.out:
        args.out.write_text(report)
    else:
        print(report,end='')
    if not complete:
        raise SystemExit('incomplete capture')
