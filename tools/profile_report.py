"""Reduce optional q4_profile records. All intervals are milliseconds."""
import json
from pathlib import Path
from statistics import mean
import sys

def records(log):
    rows=[]
    for line in log.read_text(errors='replace').splitlines():
        if 'q4_profile {' in line:
            rows.append(json.JSONDecoder().raw_decode(line.split('q4_profile ',1)[1])[0])
    return rows

def summarize(rows,timing):
    n=timing['predicted_n']-1
    if len(rows)!=n or any(r['tokens']!=1 or r['moe_calls']!=40 for r in rows):
        raise RuntimeError('expected 40 routed layers in every decode step')
    avg={k:mean(row[k] for row in rows) for k in rows[0]}
    avg.update(per_step=timing['predicted_ms']/n, outside_graph=timing['predicted_ms']/n-avg['wall'],
               cpu_other=avg['cpu']-avg['wait']+avg.get('commit_wait',0)-avg['moe']-avg['adjust']-avg['predict'],
               graph_other=avg['wall']-avg['tail']-avg['inputs']-avg['metal']-avg['cpu'])
    return {k:round(v,6) for k,v in avg.items()}

def report(path):
    data=json.loads(path.read_text())
    if not data['completed'] or not data['settings'].get('profile'):
        raise RuntimeError('expected a complete --profile run')
    rows=records(path.with_suffix('.log'))
    decode=[r for r in rows if r['tokens']==1]
    offset=0
    results=[]
    for run in data['runs']:
        timing=run['timings']
        stop=offset+timing['predicted_n']-1
        chunk=decode[offset:stop]
        results.append(summarize(chunk,timing))
        if data['settings']['backend']=='metal' and 'paired' in chunk[0]:
            if any(r['fences']+r['paired']!=41 or r['paired']>r['attempts']
                   or r['graphs']!=r['fences'] for r in chunk):
                raise RuntimeError('unexpected Metal fence or continuation count')
            if data['settings'].get('handoff') and any(r['combined']+r['paired']!=40 for r in chunk):
                raise RuntimeError('expected a direct or paired dispatch for each routed layer')
            if 'extensions' in chunk[0]:
                for r in chunk:
                    first_hits = r['paired'] - r['extended']
                    first_misses = r['attempts'] - r['extensions'] - first_hits
                    if not (0 <= r['extended'] <= r['extensions'] <= first_hits
                            and 0 <= r['cancelled'] <= first_misses
                            and r['attempts'] <= 39):
                        raise RuntimeError('conditional third graph counts are inconsistent')
                    if (r['extensions'] or r['cancelled']) and not data['settings'].get('triple'):
                        raise RuntimeError('unexpected third graph')
            if 'tiled_experts' in chunk[0]:
                # These counts are for the full UD-IQ2_XXS text trunk. Only
                # count indirect work on a hit, leaving zero-grid attempts out.
                for flag,key,count in [('project','tiled_experts',40),
                                       ('tile_dense','tiled_dense',111),
                                       ('quad_mixer','quad_mixers',80)]:
                    expected=count if data['settings'].get(flag) else 0
                    if key=='tiled_dense' and not expected and data['settings'].get('fuse_dense') and data['settings'].get('fuse_down'):
                        expected=40
                    if any(r[key]!=expected for r in chunk):
                        raise RuntimeError(f'expected {expected} {key} in each decode step')
                if data['settings'].get('fuse_dense') and data['settings'].get('fuse_shared'):
                    extra=90 if data['settings'].get('fuse_norm') else 0
                    finish=40 if data['settings'].get('fuse_down') else 0
                    extra+=2*finish
                    if any((r['dispatches'],r['fusions'],r['eliminated'])!=(1459-extra,330-finish,550+extra) for r in chunk):
                        raise RuntimeError('missing shared projection or normalization fusion')
            for r in chunk:
                if 'deferred' in r:
                    if not (0 <= r['ready_at_commit'] <= r['deferred'] <= r['combined']
                            and 0 <= r['commit_wait'] <= r['wait']+1e-5
                            and r['commit_wait'] <= r['metal']+1e-5):
                        raise RuntimeError('inconsistent overlap counters')
                    if not data['settings'].get('overlap') and r['deferred']:
                        raise RuntimeError('unexpected deferred read')
            for counter,field in [('paired_rows','paired'), ('pair_attempts','attempts'), ('combined_rows','combined')]:
                if counter in run['decode'] and sum(r[field] for r in chunk)!=run['decode'][counter]:
                    raise RuntimeError(f'GPU and cache disagree on {counter}')
        offset=stop
    return {'name':path.stem,'decode_steps':offset,'mean_ms_and_counts':results,
            'graphs':rows}

if __name__=='__main__':
    for file in sys.argv[1:]:
        path=Path(file)
        data=report(path)
        path.with_suffix('.profile.json').write_text(json.dumps(data,indent=2)+'\n')
        print(file,data['mean_ms_and_counts'])
