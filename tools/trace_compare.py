"""Check matched long decode traces and aggregate timings by actual elapsed time."""
import argparse
import json
from pathlib import Path
from statistics import mean

from compare import check, verify
from profile_report import report
from route_sim import records as route_records


def read_trace(path, reference):
    data, summary = verify(path)
    settings = data['settings']
    check(data['within_budget'] and max(summary['peak_footprint_bytes'], summary['peak_rss_bytes'])
          < 8_000_000_000, f'{path} memory budget')
    for key in ('ctx', 'batch', 'tokens', 'readers', 'repeat', 'backend', 'prefetch', 'speed_only'):
        check(settings[key] == reference['settings'][key], f'{path} changed {key}')
    check(settings['repeat'] == 1 and settings['speed_only'] and settings['backend'] == 'metal',
          f'{path} expected a single Metal timing run')
    check(Path(settings['model']).name == Path(reference['settings']['model']).name and
          data['speed_prompt'] == reference['speed_prompt'], f'{path} changed input')
    run = data['runs'][0]
    check(run['output'] == reference['runs'][0]['output'] and
          run['timings']['prompt_n'] == reference['runs'][0]['timings']['prompt_n'],
          f'{path} changed output or prompt length')
    profile = report(path)
    check(profile == json.loads(path.with_suffix('.profile.json').read_text()),
          f'{path} saved profile differs from log')
    records = [r for r in profile['graphs'] if r['tokens'] == 1]
    check(len(records) == profile['decode_steps'], f'{path} unexpected extra decode rows')
    return dict(file=path.name, **summary,
                steps=len(records), elapsed_ms=run['timings']['predicted_ms'],
                peak_cache_bytes=data['final']['peak_cache_bytes'],
                generation_tps=data['speed']['generation_tps'],
                ready_hit_ratio=run['decode']['ready_hit_ratio'],
                fences=sum(r['fences'] for r in records),
                continuations=sum(r['paired'] for r in records),
                third_graphs=sum(r.get('extended', 0) for r in records),
                cancelled_thirds=sum(r.get('cancelled', 0) for r in records),
                gpu_ms=mean(r['graph_gpu'] for r in records),
                wait_ms=mean(r['wait'] for r in records),
                settings={k: settings.get(k, False) for k in (
                    'memory_mib', 'cache_mib', 'project', 'tile_dense', 'quad_mixer',
                    'fuse_dense', 'fuse_shared', 'pair', 'triple', 'compact', 'handoff',
                    'fuse_norm','fuse_down','overlap','log_routes','poll_gpu') if k in settings})


def compare_traces(reference, paths):
    baseline, _ = verify(reference)
    runs = [read_trace(path, baseline) for path in paths]
    routes = None
    for path,run in zip(paths,runs,strict=True):
        if not run['settings'].get('log_routes'):
            continue
        rows=list(route_records(path.with_suffix('.log')))
        check(sum(phase=='d' for phase,_,_ in rows)==40*run['steps'] and
              8*len(rows)==json.loads(path.read_text())['final']['requests'],
              f'{path} incomplete expert trace')
        if routes is None:
            routes=rows
        check(rows==routes, f'{path} expert choice or order changed')
        run['routes_checked']=len(rows)
    groups = {}
    for run in runs:
        groups.setdefault(tuple(run['settings'].items()), []).append(run)
    aggregates = []
    for settings, group in groups.items():
        n = sum(r['steps'] for r in group)
        ms = sum(r['elapsed_ms'] for r in group)
        aggregates.append(dict(
            files=[r['file'] for r in group], settings=dict(settings), steps=n,
            generation_tps=1000*n/ms, step_ms=ms/n,
            gpu_ms=sum(r['gpu_ms']*r['steps'] for r in group)/n,
            wait_ms=sum(r['wait_ms']*r['steps'] for r in group)/n,
            fences_per_step=sum(r['fences'] for r in group)/n))
    return dict(reference=str(reference), runs=runs, aggregates=aggregates)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('traces', type=Path, nargs='+')
    args = parser.parse_args()
    print(json.dumps(compare_traces(args.reference, args.traces), indent=2))
