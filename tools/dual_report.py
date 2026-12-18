"""Summarize saved dual_bench JSON files without starting either server."""
import argparse
import ast
import json
import math
from pathlib import Path
import re

NA = '—'


def get(obj, path, default=None):
    for key in path.split('.'):
        if not isinstance(obj, dict) or obj.get(key) is None:
            return default
        obj = obj[key]
    return obj


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def fmt(value, digits=2, scale=1):
    if not number(value):
        return NA
    if 0 < value/scale < 0.5*10**-digits:
        return '<'+format(10**-digits, f'.{digits}f')
    return format(value/scale, f'.{digits}f')


def rate(n, seconds):
    return n/seconds if number(n) and number(seconds) and seconds else None


def delta(a, b, path):
    x, y = get(a, path), get(b, path)
    return y-x if number(x) and number(y) and y >= x else None


def ratio(a, b):
    if not number(a) or not number(b) or a > b or not b:
        return NA
    return f'{a}/{b} ({100*a/b:.1f}%)'


def cell(x):
    if x is None:
        return NA
    text = ' '.join(str(x).split())
    return (text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            .replace('|', '&#124;').replace('`', '&#96;').replace('[', '&#91;'))


def table(lines, title, fields, rows):
    if not rows:
        return
    lines.extend(['', '## '+title, '', '| '+' | '.join(fields)+' |', '|'+'---|'*len(fields)])
    lines.extend('| '+' | '.join(map(cell, row))+' |' for row in rows)


def retrieval(text):
    """Check only the two required lines, with no execution of returned code."""
    lines = text.strip().splitlines()
    numbers = bool(lines and re.fullmatch(r'641783\s*,\s*20\s*,\s*91', lines[0].strip(' `*')))
    fixed = False
    if len(lines) >= 2 and len(lines[1]) <= 256:
        try:
            body = ast.parse(lines[1].strip(' `')).body
            if len(body) == 1 and isinstance(body[0], ast.Return):
                expr = body[0].value
                fixed = (isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult)
                         and isinstance(expr.left, ast.Name) and isinstance(expr.right, ast.Name)
                         and {expr.left.id, expr.right.id} == {'price', 'qty'})
        except (ValueError, RecursionError, SyntaxError):
            pass
    return numbers, fixed


def storage(row):
    a, b = row.get('before', {}), row.get('after', {})
    reads = None
    p, q = a.get('process_disk_bytes'), b.get('process_disk_bytes')
    if p and q and p.keys() == q.keys() and all(number(p[k]) and number(q[k]) and q[k]>=p[k] for k in p):
        reads = sum(q.values())-sum(p.values())
    routed = delta(a, b, 'streamed_experts.decode.routed')
    missed = delta(a, b, 'streamed_experts.decode.read')
    expert = ratio(routed-missed, routed) if number(routed) and number(missed) else NA
    table_hits = ratio(delta(a, b, 'streamed_table.decode.hit_rows'),
                       delta(a, b, 'streamed_table.decode.unique_rows'))
    return [fmt(reads, 2, 1e9), fmt(rate(reads, row.get('wall_s')), 2, 1e9),
            fmt(delta(a, b, 'disk.weights_read_bytes'), 2, 1e9), expert, table_hits,
            fmt(delta(a, b, 'disk.written_by.kv_demotions'), 2, 1e6),
            fmt(delta(a, b, 'disk.spilled_kv_read_bytes'), 2, 1e6),
            delta(a, b, 'disk.kv_demotions'), delta(a, b, 'disk.kv_restores')]


def timings(row):
    """Compute rates from raw times. Never add draft proposals or the first token to decode."""
    response = row.get('response', {})
    t, m = response.get('timings', {}), response.get('metrics', {})
    n = get(response, 'usage.prompt_tokens', row.get('prompt_tokens'))
    prefill = get(m, 'prefill.tokens', row.get('prefill_tokens'))
    output = t.get('predicted_n')
    p, d = t.get('prompt_ms'), t.get('predicted_ms')
    wall = row.get('wall_s')
    ttft = get(m, 'request_latency.ttft_ms')
    steps = output-1 if number(output) and output else None
    bad = (not number(n) or not number(prefill) or prefill > n or not number(steps)
           or get(m, 'decode.tokens', steps) != steps or row.get('decode_steps', steps) != steps
           or row.get('completion_tokens', output) != output
           or (row.get('label') and (get(t, 'cache_n', 0) or get(m, 'cache.deduplicated_tokens', 0)))
           or row.get('prompt_tokens', n) != n or row.get('output_tokens', output) != output
           or not number(p) or not number(d) or not number(wall) or not wall
           or (steps and not d) or (prefill and not p))
    if bad:
        return [n, prefill, output, NA, NA, NA, NA, NA, NA, NA, 'invalid counters']
    choices = response.get('choices') or [{}]
    spec = m.get('speculation') or {}
    return [n, prefill, output, steps, fmt(rate(prefill, p/1000)), fmt(ttft, 3, 1000),
            fmt(rate(steps, d/1000)) if steps else NA, fmt(wall), fmt(rate(output, wall)),
            ratio(spec.get('accepted_draft_tokens'), spec.get('drafted_tokens')),
            choices[0].get('finish_reason')]


def detail(row):
    a, b = row.get('before', {}), row.get('after', {})
    start, end = a.get('process_cpu_ns'), b.get('process_cpu_ns')
    cpu = None
    if start and end and start.keys()==end.keys() and all(end[k]>=start[k] for k in start):
        cpu=rate((sum(end.values())-sum(start.values()))/1e7,row.get('wall_s'))
    steps=row.get('decode_steps')
    cycles=get(row,'response.metrics.speculation.cycles')
    gpu=delta(a,b,'model_timing.decode.total_gpu_ms')
    return [fmt(cpu,1),fmt(delta(a,b,'model_timing.prefill.total_gpu_ms'),3,1000),
            fmt(rate(gpu,steps)),cycles,fmt(rate(steps,cycles)),
            fmt(rate(get(row,'response.timings.predicted_ms'),cycles)),
            fmt(get(b,'kv.allocated_bytes'),3,1e9),fmt(get(b,'memory_actual.peak_bytes'),3,1e9)]


def resources(data, snapshots):
    fields = data.get('sample_fields', [])
    peaks = data.get('peaks', {})
    def peak(field):
        if field in peaks:
            return peaks[field]
        if field in fields:
            i = fields.index(field)
            return max((s[i] for s in data.get('samples', []) if len(s) > i and number(s[i])), default=None)
    def seen(path):
        return ', '.join(dict.fromkeys(get(s, path) for s in snapshots if get(s, path))) or NA
    metal = max((n for s in snapshots if number(n := get(s, 'memory_actual.peak_bytes'))), default=None)
    headroom = min((x for x in data.get('headroom_mib', []) if number(x)), default=None)
    pages, size = data.get('vm_pages', []), data.get('page_size')
    def swap(key):
        if len(pages) >= 2 and size:
            count = delta(pages[0], pages[-1], key)
            return fmt(count*size, 2, 2**20) if count is not None else NA
        return NA
    return [fmt(peak('footprint_bytes'), 3, 1e9), fmt(peak('rss_bytes'), 3, 1e9),
            fmt(peak('sum_lifetime_peak_bytes'), 3, 1e9), fmt(metal, 3, 1e9), headroom,
            swap('Swapins'), swap('Swapouts'), seen('memory_pressure'), seen('thermal_state')]


def status(data):
    issues = [str(data[k])[:180] for k in ('guard', 'error', 'startup_detail') if data.get(k)]
    for key in ('engine_restarts', 'retries', 'transport_failures', 'missing_log'):
        if data.get(key):
            issues.append(f'{key} {data[key]}')
    settings = data.get('settings', {})
    needed = [f'context-{n}' for n in settings.get('lengths', [])]
    if settings.get('basic'):
        needed += ['cold', 'warm', 'sustained']
    done = {r.get('label') for r in data.get('runs', [])}
    missing = [name for name in needed if name not in done]
    if missing:
        issues.append('missing '+', '.join(missing))
    if settings.get('coding') and not get(data, 'coding.completed'):
        issues.append('coding incomplete')
    for row in data.get('runs', []):
        label = row.get('label', '')
        if label.startswith('context-') and str(get(row, 'response.usage.prompt_tokens')) != label[8:]:
            issues.append('length mismatch for '+label)
        if timings(row)[-1] == 'invalid counters':
            issues.append('invalid counters for '+label)
    if not data.get('completed') or issues:
        return 'Partial' + (' · '+' · '.join(issues) if issues else '')
    return 'Complete'


def failure(turn):
    bad = next((x for x in turn.get('checks', []) if x.get('passed') is False), None)
    if not bad:
        return str(turn.get('reason', turn.get('status', 'unknown')))[:120]
    def short(value):
        return json.dumps(value, separators=(',', ':'))[:110]
    args = 'input '+short(bad['args'])+', ' if 'args' in bad else ''
    return args+'expected '+short(bad.get('expected'))+', got '+short(bad.get('actual'))


def render(captures):
    """Accept a mapping from capture label to the loaded JSON document."""
    lines = ['# Offline model measurements', '',
             'Each run is one server process group. Partial runs retain only captured requests. '
             'A dash means unavailable or inapplicable. GB and MB are decimal. MiB and GiB are binary.']
    overview, memory, performance, io, checks, problems, contexts, reasoning = [], [], [], [], [], [], [], []
    regrading = []
    costs, system = [], []
    for i, (label, data) in enumerate(captures.items(), 1):
        settings = data.get('settings', {})
        rows = data.get('runs', [])
        cases = get(data, 'coding.cases', [])
        requests = rows + [turn for case in cases for turn in case.get('turns', [])]
        budgets = {str((r.get('request') or r.get('payload') or {}).get('thinking_token_budget', 'default'))
                   for r in requests}
        def add_timing(task, row):
            performance.append([i, task, *timings(row)])
            hidden = get(row, 'response.usage.completion_tokens_details.reasoning_tokens')
            choices = get(row, 'response.choices') or [{}]
            message = choices[0].get('message', {})
            if hidden or message.get('reasoning_content'):
                reasoning.append([i, task, hidden, get(row, 'response.usage.completion_tokens'),
                                  len(message.get('content') or '')])
        initial, final = data.get('initial', {}), data.get('final', {})
        snapshots = [initial] + [r.get(k, {}) for r in rows for k in ('before', 'after')] + [final]
        kv = get(initial, 'memory_plan.model.kv_format', settings.get('kv_format'))
        limit = get(initial, 'memory_plan.budget.configured_memory_limit_bytes')
        quota = get(initial, 'disk.limit_bytes')
        overview.append([i, label, data.get('model_id') or settings.get('model'), kv, ', '.join(sorted(budgets)) or NA,
                         settings.get('memory_profile'), settings.get('ctx'), initial.get('maximum_context_tokens'),
                         fmt(data.get('process_cap'), 2, 1e9),
                         fmt(limit, 0, 2**20) if number(limit) else data.get('logged_metal_mib', settings.get('metal_mib')),
                         fmt(quota, 2, 2**30) if number(quota) else settings.get('disk_gib'), status(data)])
        memory.append([i, *resources(data, snapshots)])
        pages = data.get('vm_pages', [])
        def peak_pages(key):
            values=[s[key] for s in pages if s.get(key) is not None]
            if values and data.get('page_size'):
                return fmt(max(values)*data['page_size'],3,1e9)
            return NA
        system.append([i,peak_pages('Pages wired down'),peak_pages('Pages occupied by compressor')])
        for row in rows:
            name = row.get('label', '')
            add_timing(name, row)
            io.append([i, name, *storage(row)])
            costs.append([i,name,*detail(row)])
            if name.startswith('context-'):
                choices = get(row, 'response.choices') or [{}]
                numbers, fix = retrieval(get(choices[0], 'message.content', ''))
                actual = get(row, 'response.usage.prompt_tokens', row.get('prompt_tokens'))
                contexts.append([i, name, actual, 'yes' if str(actual)==name[8:] else 'no',
                                 'pass' if numbers else 'fail', 'pass' if fix else 'fail'])
        coding = data.get('coding', {})
        scores = {}
        if cases:
            from coding_cases import rescore
            try:
                audit = rescore(coding)
            except (KeyError, IndexError, ValueError, TypeError) as error:
                regrading.append(f'Run {i} could not be regraded ({cell(error)}).')
            else:
                scores = {case['name']: case for case in audit['cases']}
                old = audit['original_correct']
                if old is not None and old != audit['correct']:
                    regrading.append(f"Run {i} changed from {old}/{len(cases)} to "
                                     f"{audit['correct']}/{len(cases)}.")
        outcomes = {}
        for case in cases:
            name = case['name']
            states = []
            for j, turn in enumerate(case.get('turns', []), 1):
                task = name + (f' {j}' if len(case['turns'])>1 else '')
                add_timing(task, turn)
                if name in scores:
                    score = scores[name]['turns'][j-1]
                    states.append(score['status'])
                    if not score['passed']:
                        problems.append([i, task, score['status'], failure(score)])
            outcomes[name] = ' / '.join(states) or NA
        if coding or 'sse' in data or 'tool' in data or data.get('error')=='empty SSE':
            passed = sum(c['passed'] for c in scores.values())
            score = f'{passed}/{len(cases)}' if scores else NA
            tool = get(data, 'tool.pass')
            checks.append([i, score, *(outcomes.get(name) for name in
                           ('pagination_bug', 'ledger', 'lru_trace', 'tariff_revision')),
                           ('pass' if data['sse'].strip()=='OK' else 'fail') if data.get('sse') is not None
                           else ('fail' if data.get('error')=='empty SSE' else NA),
                           {True:'pass', False:'fail'}.get(tool, NA)])
    table(lines, 'Configurations', ['Run', 'Capture', 'Model', 'KV', 'Thinking budget', 'Profile', 'Requested context',
          'Server context', 'Process cap GB', 'Metal cap MiB', 'Disk cap GiB', 'Status'], overview)
    table(lines, 'Memory and host conditions', ['Run', 'Footprint GB', 'RSS GB', 'Lifetime sum GB',
          'Metal GB', 'Min headroom MiB', 'Swap in MiB', 'Swap out MiB', 'Pressure', 'Thermal'], memory)
    lines += ['', 'The first two peaks are sampled across the process group. Lifetime sum adds process '
              'high-water marks that may occur at different times. Metal is the highest reported allocation peak. '
              'Memory measures overlap. Swap deltas cover the whole Mac. Pressure and thermal readings are snapshots.']
    table(lines, 'System-wide peaks', ['Run', 'Wired GB', 'Compressor GB'], system)
    table(lines, 'Per-request throughput', ['Run', 'Request', 'Input', 'Prefill', 'Output', 'Steps',
          'Prompt t/s', 'TTFT s', 'Decode t/s', 'Wall s', 'Wall t/s', 'Accepted / drafted', 'Finish'], performance)
    if performance:
        lines += ['', 'Input includes template and cached tokens. Prompt rate uses processed prefill tokens. '
                  'TTFT is server time to first token. Decode counts only emitted steps after that token. '
                  'Reported tokens include reasoning when present. Different tokenizers produce different counts. '
                  'Wall rate uses all output tokens over client elapsed time. Length means the token limit was reached. '
                  'Cold and warm use distinct prompt salts. Only the tariff follow-up shares its conversation salt.']
    table(lines, 'Model timing and resources', ['Run','Request','CPU %','GPU prefill s',
          'GPU decode ms/step','Cycles','Steps/cycle','ms/cycle','KV after GB','Metal peak so far GB'],costs)
    if costs:
        lines += ['', 'CPU covers the measured server family with 100% per core. GPU durations use the runtime’s '
                  'model counters, which can include stalls. Each cycle rate uses emitted steps. KV and Metal overlap.']
    table(lines, 'Requests with reasoning', ['Run', 'Request', 'Reasoning tokens', 'Total output tokens',
          'Answer characters'], reasoning)
    if reasoning:
        lines += ['', 'A high decode rate can coincide with an empty visible answer. The thinking budget '
                  'is the request setting. Default means the field was omitted.']
    table(lines, 'Request reads and cache hits', ['Run', 'Request', 'Process GB', 'Process GB/s', 'Weights GB',
          'Expert hits / routed', 'Table hits / unique', 'KV spill MB', 'KV restore MB',
          'Demotions', 'Restores'], io)
    if io:
        lines += ['', 'Process reads use matching process IDs before and after a request, divided by wall time '
                  'for GB/s. Weight and KV byte counts come from engine counters. KV spill counts page demotion '
                  'writes. Expert and lookup-table hit ratios cover decode only. Counters can overlap.']
    table(lines, 'Build transcript checks', ['Run', 'Request', 'Actual input', 'Exact length',
          'Ticket and values', 'Return statement'], contexts)
    if contexts:
        lines += ['', 'Checks require 641783, 20, 91 on line one and multiplication of price and qty on line two. '
                  'Explanations and proposed tests were not scored.']
    table(lines, 'Coding and API checks', ['Run', 'Cases passed / captured', 'Pages', 'Reserve', 'LRU',
          'Tariff turns 1 / 2', 'SSE', 'Tool'], checks)
    if checks:
        lines += ['', 'The report regrades captured answers with coding-v3 and leaves the raw captures unchanged. '
                  'The checker permits a literal ValueError guard and fails the answer if a test reaches it. '
                  'The tariff case allows bounded iteration over the supplied unit count, through 12,345. '
                  + ' '.join(regrading), '',
                  'The four coding cases use a bounded Python subset or an exact cache trace. '
                  'Zero entries require zero pages. Both tariff turns must pass. Unsupported responses remain '
                  'unverified. The API checks are separate.']
    table(lines, 'First failure per coding turn', ['Run', 'Task', 'Status', 'Evidence'], problems)
    return '\n'.join(lines)+'\n'


def load(path):
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {'error': 'incomplete or invalid JSON'}
    log = path.with_suffix('.log')
    if data.get('error') and not data.get('initial') and log.is_file():
        with log.open('rb') as f:
            f.seek(max(0, log.stat().st_size - 65536))
            tail = f.read().decode(errors='replace')
        match = re.search(r'require (\d+) bytes but the Metal memory budget is (\d+) bytes', tail)
        ctx = re.search(r'--max-context (\d+) exceeds the (\d+) tokens', tail)
        metal = re.search(r'(\d+) MiB Metal,', tail)
        if metal:
            data['logged_metal_mib'] = int(metal[1])
        if match:
            data['startup_detail'] = f'Metal needs {match[1]} bytes, limit {match[2]} bytes'
        elif ctx:
            data['startup_detail'] = f'{ctx[1]} tokens requested, {ctx[2]} available'
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('captures', nargs='+', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.out and args.out.resolve() in [p.resolve() for p in args.captures]:
        parser.error('use a separate Markdown output path')
    labels = [p.name for p in args.captures]
    if len(set(labels)) < len(labels):
        labels = [str(p) for p in args.captures]
    report = render({label: load(p) for label, p in zip(labels, args.captures)})
    if args.out:
        args.out.write_text(report)
    else:
        print(report, end='')
