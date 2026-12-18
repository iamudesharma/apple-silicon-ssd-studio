"""Run all five native profiles sequentially, preserving individual benchmark JSON and logs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from budgets import PROFILES, available_mib
from draft_report import validate
from run import ROOT


def sweep(out, accuracy):
    out.mkdir(parents=True,exist_ok=True)
    name='accuracy' if accuracy else 'profile'
    reference=ROOT/'results/verified'/('extended.json' if accuracy else 'longer.json')
    flags=['--extended'] if accuracy else ['--speed-only','--tokens','128','--repeat','1']
    captures=[out/f'{name}-{p}.json' for p in PROFILES]
    summary=out/f'{name}-summary.json'
    if any(path.exists() or path.with_suffix('.log').exists() for path in captures) or summary.exists():
        raise SystemExit('select a new output directory to preserve existing measurements')
    rows=[]
    for profile, dest in zip(PROFILES,captures):
        if rows:
            time.sleep(5)
        if (available_mib() or 0)<4096:
            raise SystemExit('host headroom below 4 GiB, stopped before '+profile)
        subprocess.run([sys.executable,str(ROOT/'tools/bench.py'),'--port','18141','--memory-profile',
                        profile,'--dflash2',*flags,'--out',str(dest)],check=True)
        r=validate(dest,reference)
        rows.append(r)
        summary.write_text(json.dumps(rows,indent=2)+'\n')
        if len(rows)>=2 and all(x['resources']['system_swap_change_bytes']>0 for x in rows[-2:]):
            raise SystemExit('host swap grew during two consecutive runs')
    print(summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--accuracy',action='store_true',help='use the 24-answer suite instead of the 128-token speed case')
    args=parser.parse_args()
    sweep(args.out,args.accuracy)
