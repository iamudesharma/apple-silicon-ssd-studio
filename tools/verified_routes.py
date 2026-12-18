"""Compare committed expert IDs, excluding rejected verification suffixes."""
from argparse import ArgumentParser
import json
from pathlib import Path

from compare import check, verify


def selected(path):
    d,_ = verify(path)
    check(len(d['runs']) == 1 and d['settings']['log_routes'] and d['settings']['speed_only'],
          f'{path} use --repeat 1 --speed-only --log-routes')
    before = d['startup_counters']['requests']//8
    prompt = d['runs'][0]['prompt']['requests']//8
    captured = []
    group = []
    boundary = False
    proposed = accepted = 0

    def finish(n):
        # Target FFNs are evaluated layer-major. The anchor and first
        # accepted rows are the only inputs retained across a rollback.
        width,extra=divmod(len(group),40)
        check(width and not extra and 0 < n <= width, 'invalid verification group')
        check([r[0] for r in group]==[i for i in range(40) for _ in range(width)],
              'layer coverage or order differs')
        for j in range(n):
            captured.extend(group[j::width])
        group.clear()

    pre = []
    raw = 0
    for line in path.with_suffix('.log').read_text(errors='replace').splitlines():
        if 'q4_route ' in line:
            if boundary:
                if group:
                    check(len(group)==40,'missing acceptance record')
                    finish(1)
                boundary=False
            phase,*ids=line.split('q4_route ',1)[1].split()
            il,*chosen=map(int,ids)
            check(0<=il<40 and len(chosen)==len(set(chosen))==8 and min(chosen)>=0 and max(chosen)<256,
                  f'invalid expert selection at row {raw}')
            raw += 1
            if raw <= before:
                continue
            row=(il,tuple(chosen))
            if raw <= before+prompt:
                pre.append(row)
            else:
                group.append(row)
        elif 'q4_stats {' in line:
            boundary=True
        elif 'q4_verified ' in line:
            count,n=map(int,line.split('q4_verified ',1)[1].split())
            check(0<=n<=count and len(group)==40*(count+1),'inconsistent verification width')
            proposed += count
            accepted += n
            finish(n+1)
    if group:
        check(len(group)==40,'missing final acceptance record')
        finish(1)
    timing=d['runs'][0]['timings']
    check((proposed,accepted)==(timing.get('draft_n',0),timing.get('draft_n_accepted',0)),
          'draft accounting mismatch')
    check(len(captured)==40*d['speed']['decode_steps'] and raw*8==d['final']['requests'],
          'selection count mismatch')
    return pre,captured,d


def compare(reference, candidate):
    pre,rows,control=selected(reference)
    pre2,rows2,test=selected(candidate)
    check(control['speed_prompt']==test['speed_prompt'] and len(rows)==len(rows2),'workloads differ')
    mismatched=[i for i,(x,y) in enumerate(zip(rows,rows2,strict=True)) if x!=y]
    different=sum(set(x[1])!=set(y[1]) for x,y in zip(rows,rows2,strict=True))
    return dict(reference=str(reference),candidate=str(candidate),prompt_equal=pre==pre2,
                same_output=control['runs'][0]['output']==test['runs'][0]['output'],
                committed_rows=len(rows),ordered_route_differences=len(mismatched),
                set_differences=different,
                first_step_layer=divmod(mismatched[0],40) if mismatched else None)


if __name__ == '__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('candidate',type=Path)
    a=p.parse_args()
    print(json.dumps(compare(a.reference,a.candidate),indent=2))
