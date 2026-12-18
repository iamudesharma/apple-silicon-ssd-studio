"""Summarize native one-request DFlash2 captures and check committed route parity."""
import argparse
from pathlib import Path

from compare import check
from draft_report import validate
from profile_report import records
from verified_routes import compare, selected


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'results/verify-opt/dev'
SERIAL = ROOT / 'results/overlap-dev/ids.json'
NEW = ('queue_flushes', 'planned_layers', 'planned_rows', 'batch_handoffs', 'batch_handoff_rows')
ERRORS = (OSError, ValueError, RuntimeError, TypeError, KeyError, IndexError,
          ZeroDivisionError, StopIteration, AttributeError)


def capture(path):
    for file in (path, path.with_suffix('.log')):
        check(file.is_file(), f'missing {file.name}')
    check(not path.with_suffix('.partial').exists(), 'unfinished .partial file')
    # Checks completion, logged selections, rollbacks and speculative row counts.
    return selected(path)[2]


def schedule(path, data):
    """Restrict counts to the same graph interval as draft_report.validate."""
    graphs = records(path.with_suffix('.log'))
    boundary = next(i for i, g in enumerate(graphs)
                    if g['moe_calls'] and g['tokens'] == data['speed']['prompt_tokens'])
    graphs = graphs[boundary+1:]
    target = [g for g in graphs if g['moe_calls']]
    draft = len(graphs) - len(target)
    run = data['runs'][0]
    decode, opts = run['decode'], data['settings']
    checks = run['timings']['draft_verification_steps']
    check(draft >= checks and checks == sum(g['tokens'] > 1 for g in target)
          and (opts.get('draft_min_prob') or draft == checks),
          'missing or inconsistent draft profiles')
    for name, key in (('combined', 'combined_rows'), ('paired', 'paired_rows')):
        check(sum(g[name] for g in target) == decode[key], f'{name} profile mismatch')
    counters = {}
    if any(k in decode or any(k in g for g in target) for k in NEW):
        for k in NEW:
            check(k in decode and all(k in g for g in target), f'partial {k} telemetry')
            counters[k] = sum(g[k] for g in target)
            check(counters[k] == decode[k] and
                  counters[k] + run['prompt'][k] + data['startup_counters'][k] == data['final'][k],
                  f'inconsistent {k} telemetry')
        check(0 <= counters['batch_handoffs'] <= counters['planned_layers'] <= 40*len(target)
              and 0 <= counters['batch_handoff_rows'] <= counters['planned_rows'] <= decode['requests']//8
              and counters['batch_handoff_rows'] <= decode['combined_rows']
              and 0 <= counters['queue_flushes'] <= decode['pipelined_rows'],
              'invalid plan or handoff counts')
    else:
        check('queue_depth' not in opts, 'missing queue telemetry')
        # The original pipeline flushed after four rows or at a layer end.
        # Infer this only if every eligible row actually took that path.
        widths = [g['tokens'] for g in target if g['tokens'] > 1]
        if widths and opts['pipeline'] and decode['pipelined_rows'] == 40*sum(widths):
            counters['queue_flushes'] = 40*sum((n+3)//4 for n in widths)
    return counters


def table(headers, rows):
    def line(cells):
        return '| ' + ' | '.join(str(x).replace('|', '\\|') for x in cells) + ' |'
    return [line(headers), line(['---']*len(headers)), *map(line, rows), '']


def row(path, serial, control):
    data = capture(path)
    opts = data['settings']
    check(opts.get('dflash2') and opts.get('profile'), 'requires --profile --dflash2')
    result = validate(path, serial or path)
    counts = schedule(path, data)
    run = data['runs'][0]
    spec, ms = result['speculative'], result['profile_per_emitted_token']
    summary, resources = result['summary'], result['resources']
    steps = spec['emitted']
    gpu = [ms[k] for k in ('target_graph_ms', 'draft_graph_ms', 'expert_ms')]
    name = path.stem
    timing = [name, steps, f"{run['timings']['predicted_ms']/1000:.3f}",
              f"{result['generation_tps']:.2f}", f"{ms['step_ms']:.2f}",
              *(f'{v:.2f}' for v in (*gpu, sum(gpu), result['route_ms'])),
              f"{spec['accepted']}/{spec['proposed']} ({spec['acceptance']:.1%})"]
    flushes = counts.get('queue_flushes')
    mark = '≈' if 'planned_layers' not in counts else ''
    queue = '—' if flushes is None else f'{mark}{flushes} ({flushes/steps:.2f})'
    def pair(a, b):
        return f'{counts[a]}/{counts[b]}' if a in counts else '—'
    scheduling = [name, spec['cycles'], spec['target_rows'],
                  f"{ms['target_syncs']:.2f}/{ms['draft_syncs']:.2f}", queue,
                  pair('planned_layers', 'planned_rows'), pair('batch_handoffs', 'batch_handoff_rows'),
                  opts.get('queue_depth', 4), opts.get('batch_project', 'off'), opts.get('verify_dense', 0)]
    peak = [summary['peak_footprint_bytes'], summary['peak_rss_bytes'], resources['peak_metal_allocated_bytes']]
    reads = run['decode']['process_read_bytes']/1e9
    task = summary['max_task_swapins']
    swap = f"{task if task >= 0 else '—'}/{summary['max_system_swapout_pages']}"
    memory = [name, '/'.join(f'{v/1e9:.3f}' for v in peak), f'{reads:.2f}',
              f"{reads*1000/run['timings']['predicted_ms']:.2f}", f"{run['decode']['ready_hit_ratio']:.1%}",
              swap, f"{resources['system_swap_change_bytes']/2**20:+.1f}"]
    notes = []
    if max(peak[:2]) >= 8_000_000_000:
        notes.append('peak RSS or footprint reached 8 GB')
    if opts.get('batch_project') == 'verify' or opts.get('verify_groups'):
        notes.append('includes the reference projection for bitwise validation')
    if opts.get('batch_project') == 'handoff' and not counts.get('batch_handoffs'):
        notes.append('requested batch handoff never ran')
    if opts.get('route_plan') and not counts.get('planned_rows'):
        notes.append('requested route plan never ran')
    parity = [name, steps*40]
    for ref in (serial, control):
        if not ref:
            parity.extend(['—', '—'])
            continue
        diff = compare(ref, path)
        parity.append(f"{diff['ordered_route_differences']}/{diff['set_differences']}")
        parity.append('/'.join('yes' if diff[k] else 'no' for k in ('prompt_equal', 'same_output')))
    return (timing, scheduling, memory, parity), notes


def report(paths, serial, control):
    errors, notes = [], []
    def reference(path, draft):
        try:
            data = capture(path)
            check(bool(data['settings'].get('dflash2')) == draft, 'wrong reference type')
            return path
        except ERRORS as exc:
            errors.append(f'{path.name} reference unavailable ({str(exc) or type(exc).__name__})')
    serial = reference(serial, False)
    control = reference(control, True)
    tables = [[], [], [], []]
    for path in paths:
        try:
            rows, issues = row(path, serial, control)
        except ERRORS as exc:
            errors.append(f'{path.stem} excluded ({str(exc) or type(exc).__name__})')
            continue
        for rows_out, values in zip(tables, rows, strict=True):
            rows_out.append(values)
        notes.extend(f'{path.stem} {issue}' for issue in issues)
    if not paths:
        errors.append('No captures found')
    lines = ['# Native DFlash2 decode', '']
    if errors:
        lines.extend(['**Incomplete report**', '', *(f'- {e}' for e in errors), ''])
    if tables[0]:
        lines += table(['Run', 'Emitted', 'Decode s', 'tok/s', 'ms/tok', 'Target', 'Draft',
                        'Experts', 'GPU sum', 'Route wait', 'Accepted'], tables[0])
        lines += ['GPU and route times are milliseconds per emitted token. Decode excludes the first output '
                  'token. Rejected rows count toward work only. Target includes expert work encoded in its graph. '
                  'The Experts column covers separate commands. GPU sum excludes blits and can include '
                  'overlapping or queued work. Route wait includes reads and slot acquisition. '
                  'Throughput uses elapsed decode time.', '']
        lines += table(['Run', 'Cycles', 'Target rows', 'Fences T/D', 'Flushes (per token)',
                        'Plans L/R', 'Handoffs L/R', 'Depth', 'Batch mode', 'Dense mask'], tables[1])
        lines += ['Fences are target/draft graph synchronizations per emitted token. '
                  'Queue flushes are separate and can wait on multiple commands. '
                  'L/R counts layer calls and rows. ≈ marks inferred four-row flushes. A dash means unavailable.', '']
        lines += table(['Run', 'Peak footprint/RSS/Metal GB', 'Read GB', 'Read GB/s', 'Ready hits',
                        'Swap in/out', 'Swap Δ MiB'], tables[2])
        lines += ['Peaks cover the run and share memory. Reads are process disk counters during decode. '
                  'Swap shows task ledger swap-ins and host swap-out pages. The change in usage is host-wide.', '']
        lines += table(['Run', 'Rows', 'Serial order/set', 'Prompt/text', 'Control order/set', 'Prompt/text'], tables[3])
        lines += ['Route differences compare all eight IDs per committed decode row, first in rank order '
                  'and then as sets. Prompt/text reports exact matches for prompt routes and generated text. '
                  'These checks cover the timed prompt only.', '']
    lines += [f'- {note}' for note in notes]
    return '\n'.join(lines).rstrip()+'\n', bool(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='*', type=Path, help='optional subset of capture JSON files')
    parser.add_argument('--directory', type=Path, default=DEFAULT)
    parser.add_argument('--baseline', type=Path, default=SERIAL)
    parser.add_argument('--control', type=Path, help='default is control.json in the capture directory')
    parser.add_argument('--out', type=Path, help='write Markdown instead of printing it')
    args = parser.parse_args()
    control = args.control or args.directory/'control.json'
    paths = args.files
    if not paths:
        # A crash may leave only a log, an incomplete JSON or a temporary file.
        found = {p.with_suffix('.json') for p in args.directory.glob('*')
                 if p.suffix in {'.json', '.log', '.partial'} and not p.name.endswith('.profile.json')}
        paths = sorted(found, key=lambda p: (p != control, p.name))
    text, incomplete = report(paths, args.baseline, control)
    if args.out:
        if args.out.suffix.lower() != '.md':
            parser.error('--out requires a .md file')
        args.out.write_text(text)
    else:
        print(text, end='')
    return int(incomplete)


if __name__ == '__main__':
    raise SystemExit(main())
