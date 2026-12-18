"""Compare the guarded offline server's memory profiles sequentially on identical workloads."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from budgets import PROFILES, available_mib
from run import ROOT
from workload_report import pooled, validated


def headroom(seconds=160):
    deadline=time.monotonic()+seconds
    consecutive=0
    while time.monotonic()<deadline:
        mib=available_mib()
        consecutive=consecutive+1 if mib is not None and mib>=7000 else 0
        if consecutive>=2:
            return mib
        time.sleep(3)
    raise SystemExit('not enough host headroom to continue the sweep')


def sweep(out, profiles, ctx):
    out.mkdir(parents=True,exist_ok=True)
    for profile in profiles:
        dest=out/f'{profile}.json'
        if any(dest.with_suffix(s).exists() for s in ('.json','.log','.partial')):
            raise SystemExit(f'choose a fresh output path for {profile}')
        print(f'{profile}, {headroom()} MiB available', flush=True)
        subprocess.run([sys.executable,str(ROOT/'tools/peer_bench.py'),'--memory-profile',
                        profile,'--ctx',str(ctx),'--suite','--out',str(dest)],check=True)
        capture=validated(dest)
        summary=pooled(capture)
        (out/f'{profile}-rates.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
        if summary['swapout_pages']*capture['page_size']>=128*2**20:
            raise SystemExit('host swapped out 128 MiB or more, ending sweep')
        if profile!=profiles[-1]:
            time.sleep(5)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ctx',type=int,default=16384)
    parser.add_argument('--profiles',choices=PROFILES,nargs='+',default=PROFILES)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    sweep(args.out,args.profiles,args.ctx)
