"""Profile saved dual_bench requests. Does not load models, launch processes or sample the host."""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote

from dual_report import NA, cell, delta, fmt, get, number, rate, status, table, timings


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/dual'
DEFAULTS = tuple(BASE / (name + '.json') for name in (
    'qwen4-16k', 'inkling-bf16', 'inkling-chunk-check', 'inkling-chunk-131k'))
OUT = ROOT / 'results/stability/inkling-profile.md'
SRC = 'https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/'
TRIAL = '98ce2bda9e89485c2e0e3113dffa81d2d66d65ae09ca771b94daefc67d1c0f62'


def process_delta(a, b, key):
    start, end = a.get(key), b.get(key)
    if not start or not end or start.keys() != end.keys():
        return None
    values = [delta(start, end, pid) for pid in start]
    return sum(values) if all(number(v) for v in values) else None


def percent(part, total):
    if number(part) and number(total) and 0 < total and part <= total:
        return f'{100*part/total:.1f}%'
    return NA


def phase(row, kind):
    """Counters are lifetime totals. Only subtract matched phase endpoints."""
    a, b = row['before'], row['after']
    stream = f'streamed_experts.{kind}.'
    def metric(path):
        return delta(a, b, path)
    def experts(key):
        return metric(stream + key)
    routed, misses = experts('routed'), experts('read')
    hits = routed - misses if number(routed) and number(misses) else None
    times = row['response']['timings']
    count = times['prompt_n'] if kind == 'prefill' else row.get('decode_steps',times['predicted_n'] - 1)
    ms = times['prompt_ms' if kind == 'prefill' else 'predicted_ms']
    result = dict(tokens=count, ms=ms, gpu=metric(f'model_timing.{kind}.total_gpu_ms'),
                  wall=metric(f'model_timing.{kind}.total_wall_ms'),
                  routed=routed, misses=misses, hits=hits, read=experts('read_bytes'),
                  prefetched=experts('prefetched'),
                  table_hits=metric(f'streamed_table.{kind}.hit_rows'),
                  table_rows=metric(f'streamed_table.{kind}.unique_rows'))
    for name in ('pickup', 'work', 'resume'):
        result[name] = experts(f'host_steps.{name}_ms.total')
    return result


def phase_row(label, p):
    count = p['tokens']
    def per(key, scale=1):
        return fmt(rate(p[key], count), 2, scale)
    return [label, count, fmt(rate(count, p['ms']/1000)), per('ms'), per('wall'), per('gpu'),
            ' / '.join(per(k) for k in ('pickup', 'work', 'resume')),
            fmt(p['read'], 2, 1e9), per('read', 1e6), percent(p['hits'], p['routed']),
            percent(p['prefetched'], p['misses']), percent(p['table_hits'], p['table_rows'])]


def total_weight_check(row, p, d):
    a, b = row['before'], row['after']
    lookup = delta(a, b, 'streamed_table.read_bytes')
    if 'streamed_table' in a and 'streamed_table' in b and a['streamed_table'] is b['streamed_table'] is None:
        lookup = 0
    total = delta(a, b, 'disk.weights_read_bytes')
    valid = all(number(n) for n in (total, lookup, p['read'], d['read']))
    return total, lookup, (total == p['read'] + d['read'] + lookup if valid else None)


def activity(label, row):
    a, b = row['before'], row['after']
    proc = process_delta(a, b, 'process_disk_bytes')
    cpu = process_delta(a, b, 'process_cpu_ns')
    s = get(row, 'response.metrics.speculation', {})
    accepted, drafted = s.get('accepted_draft_tokens'), s.get('drafted_tokens')
    total, lookup, matched = total_weight_check(row, phase(row, 'prefill'), phase(row, 'decode'))
    return [label, b.get('verify_rows'), s.get('cycles'), delta(a,b,'scheduler.decode_batches'),
            f'{accepted}/{drafted}' if number(accepted) and number(drafted) else NA,
            percent(accepted, drafted), fmt(row['wall_s']), fmt(cpu, 2, 1e9),
            fmt(proc, 2, 1e9), fmt(rate(proc, row['wall_s']), 2, 1e9),
            fmt(total, 2, 1e9), fmt(lookup, 3, 1e6),
            fmt(get(b, 'kv.allocated_bytes'), 1, 1e6),
            fmt(delta(a,b,'disk.spilled_kv_read_bytes'), 2, 1e6),
            delta(a,b,'disk.kv_demotions')], matched


def comparison(datasets):
    """Call out the two equal-output windows only when their messages match."""
    if len(datasets) < 2 or tuple(path for path, _ in datasets[:2]) != DEFAULTS[:2]:
        return []
    rows = [data.get('runs', [])[:2] for _, data in datasets[:2]]
    if not all([r['label'] for r in pair] == ['cold', 'warm'] for pair in rows):
        return []
    if any(timings(r)[-1] == 'invalid counters' or r.get('output_tokens') != 128
           or get(r,'request.messages') != get(rows[0][0],'request.messages') for pair in rows for r in pair):
        return []
    values = []
    for pair in rows:
        d = [phase(r, 'decode') for r in pair]
        def total(key):
            return sum(x[key] for x in d)
        keys = ('read', 'hits', 'routed', 'ms', 'work', 'tokens')
        if not all(number(p[k]) for p in d for k in keys):
            return []
        n = total('tokens')
        values.append([fmt(total('ms')/n), fmt(total('read')/n,1,1e6),
                       percent(total('hits'), total('routed')), fmt(total('work')/n)])
    q, i = values
    return [f'For the same short prompt and two 128-token responses each, **Inkling took {i[0]} ms '
            f'per emitted decode token vs {q[0]} ms for Qwen4**. Inkling had a higher expert hit rate '
            f'({i[2]} vs {q[2]}) but read {i[1]} vs {q[1]} MB of expert data per token. '
            f'Its expert host work measured {i[3]} vs {q[3]} ms per token. '
            'These timings overlap. They do not identify how much faster either model would run with a faster SSD.', '']


def render(datasets, out=OUT):
    lines = ['# Inkling and Qwen4 phase profile on M1 Pro', '', *comparison(datasets),
             '## Saved inputs', '']
    phases = {'prefill': [], 'decode': []}
    requests, checks, skipped = [], [], []
    for i, (path, data) in enumerate(datasets, 1):
        key = f'R{i}'
        s = data['settings']
        plan = get(data, 'initial.memory_plan.model', {})
        trial = s.get('inkling_trial_sha256')
        runtime = 'one-chunk trial' if trial == TRIAL else ('custom trial' if trial else 'release')
        name = quote(os.path.relpath(path, out.parent), safe='/.-_')
        slots = get(data, 'initial.streamed_experts.slots', NA)
        mib = fmt(get(data, 'initial.memory_plan.budget.configured_memory_limit_bytes'),0,2**20)
        lines.append(f"- **{key}** [{cell(path.name)}]({name}) · {cell(s['model'])} {runtime} · "
                     f"{cell(s.get('memory_profile'))}, {cell(s.get('ctx'))} context, {mib} MiB Metal limit · "
                     f"{cell(plan.get('kv_format', NA))} KV, {cell(plan.get('kv_page_bytes', NA))} B/page · "
                     f"{slots} initial expert slots · {fmt(get(plan,'memory.shared_prefill_bytes'),1,1e6)} MB "
                     f"planned shared prefill · {cell(status(data))}")
        for row in data.get('runs', []):
            label = f"{key} {row.get('label','?')}"
            if (timings(row)[-1] == 'invalid counters' or not row.get('before') or not row.get('after')
                    or get(row,'response.timings.prompt_n') != get(row,'response.metrics.prefill.tokens')):
                skipped.append(label)
                continue
            for kind in phases:
                phases[kind].append(phase_row(label, phase(row, kind)))
            values, matched = activity(label, row)
            checks.append(matched)
            requests.append(values)
    if skipped:
        lines.extend(['', 'Skipped rows with invalid or missing measurements — ' + cell(', '.join(skipped))])
    lines.extend(['',
        'The first two labels in each short run use separate prompt salts. Warm means the process '
        'remained loaded. Longer outputs can end at different lengths. Rates use uncached input rows '
        'or emitted output tokens after the first. The first token belongs to prefill. '
        'All deltas come from the snapshots immediately bracketing one request. A dash marks unavailable data.',
        '',
        'Each time is in **ms per token**. API covers the reported phase. Model wall covers model commands. '
        'The [GPU span]('+SRC+'runtime/metal/MetalBackend.hpp#L302-L310) includes time between '
        'command buffers, including CPU and storage waits. Expert [pickup, work and resume]('+
        SRC+'runtime/metal/MetalBackend.mm#L828-L842) are sums over measured host steps divided by tokens. '
        'These are overlapping views, so adding them or subtracting them to estimate kernel time would be misleading.',
        '',
        'Expert hits use [distinct routes per load]('+SRC+'runtime/model/ExpertStore.cpp#L557-L588). '
        'The ahead column counts misses fully covered by read-ahead. Expert bytes already include '
        '[speculative reads]('+SRC+'runtime/model/ExpertStore.cpp#L817-L835). '
        'Table hits use unique lookup rows. MB and GB are decimal.'])
    headers = ('Request','Tokens','t/s','API','Model wall','GPU span','Pickup / work / resume',
               'Experts GB','MB/token','Hit','Ahead','Table hit')
    table(lines, 'Prefill', headers, phases['prefill'])
    table(lines, 'Decode', headers, phases['decode'])
    table(lines, 'Speculation, process activity and KV', (
        'Request','Verify','Spec cycles','Batches','Accepted/drafted','Accept','Wall s','CPU s',
        'Process GB','GB/s','Weight GB','Table MB','KV MB','KV spill read MB','Demotions'), requests)
    lines.extend(['',
        'Spec cycles count [only cycles that proposed eligible tokens]('+SRC+'runtime/engine/Engine.cpp#L2013-L2019). '
        'The [eligible draft count]('+SRC+'runtime/model/Runtime.cpp#L3446-L3467) excludes some verified rows. '
        'Auto is a policy. Exact verification widths and per-request scheduler batches were absent from the original snapshots. '
        'Neither token proposals nor acceptance count as additional emitted tokens.',
        '',
        'CPU seconds sum user and system time across the same [process family](../../tools/peer_bench.py#L26-L37). '
        'Process reads divided by client wall time give whole-request GB/s. Physical NVMe throughput, queue waits and '
        'per-phase CPU utilization were not recorded. KV is allocated pool size after each request, including free pages. '
        'The spill and demotion columns count KV tier activity only.',
        '',
        f"Expert reads for both phases plus lookup bytes reconcile exactly to weight reads in {checks.count(True)}/{len(checks)} "
        f"requests ({checks.count(False)} mismatches, {checks.count(None)} missing comparisons). "
        'Process reads and weight traffic overlap. Count each view separately.',
        '',
        '## Architecture and missing attribution', '',
        '- [Inkling]('+SRC+'runtime/model/Inkling2Loop.hpp#L3-L32) repeats blocks 6–17 three times, '
        'so 24 weight blocks produce 48 attention applications, each with KV state. It selects eight of '
        '128 experts of width 1,152. Twenty physical attention layers have a 1,024-token sliding window.',
        '- [Qwen4]('+SRC+'runtime/model/Qwen4Exp.hpp#L170-L215) has 40 layers with full attention every fourth '
        'layer and Gated DeltaNet elsewhere. It selects eight of 256 experts of width 512 and streams a separate '
        'per-layer lookup table. Both base captures used BF16 KV. The longer Inkling runs changed KV format, '
        'prefill grouping and memory settings together. Their differences cannot isolate a single change.',
        '- For exact batch counts, capture [scheduler.decode_batches]('+SRC+'runtime/engine/Status.cpp#L662-L666) '
        'at each boundary. To separate [draft and target verification]('+SRC+'runtime/model/Runtime.cpp#L4366-L4414), '
        'mark the [existing command split]('+SRC+'runtime/metal/MetalBackend.mm#L2271-L2282) and record '
        'completed buffer timestamps, the intervening gap and actual verify rows. Target time includes commit. '
        'The [upstream per-dispatch profiler]('+SRC+'dev/benchmarks/decode_profile.mm#L1-L59) changes execution '
        'order and synchronization. Its isolated replay times cannot establish live kernel shares.',
        '',
        'Regenerate with `python3 -B tools/inkling_profile.py`. Append further saved runs with '
        '`--add PATH.json` and select a new report with `--out PATH.md`.'])
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--add', type=Path, action='append', default=[], help='Append another dual_bench capture')
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args(argv)
    if args.out.suffix != '.md' or args.out.is_symlink():
        parser.error('Use a Markdown file')
    paths = [*DEFAULTS, *(p.resolve() for p in args.add)]
    if len(set(paths)) != len(paths) or any(p.suffix != '.json' for p in paths):
        parser.error('Use distinct JSON captures')
    datasets = [(p, json.loads(p.read_text())) for p in paths]
    report = render(datasets, args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report)
    print(args.out)


if __name__ == '__main__':
    main()
