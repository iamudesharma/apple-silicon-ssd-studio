"""Profile the native 54/128 workload with one change at a time on the internal SSD."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from budgets import available_mib
from run import ROOT

QUEUE = '--queue-depth 8'
ROUTES = QUEUE+' --route-plan'
BATCH = ROUTES+' --batch-project on'
HANDOFF = ROUTES+' --batch-project handoff'
TRIALS = {
    'base':'', 'queue':QUEUE, 'routes':ROUTES, 'batch':BATCH, 'handoff':HANDOFF,
    'q5':'--verify-dense 1', 'q4':'--verify-dense 2', 'q6':'--verify-dense 4',
    'q8':'--verify-dense 8', 'paired':'--verify-dense 15',
    'all':HANDOFF+' --verify-dense 15', 'mixer':'--verify-dense 16',
    'head':'--verify-dense 32','qkv':'--verify-dense 64',
    'selective':'--verify-dense 124','combined':HANDOFF+' --verify-dense 124',
    'queued':QUEUE+' --verify-dense 124', 'planned':ROUTES+' --verify-dense 124',
    'batched':BATCH+' --verify-dense 124','repeat':'',
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--only',nargs='+',choices=TRIALS,default=list(TRIALS))
    p.add_argument('--port',type=int,default=18164)
    args=p.parse_args()
    args.directory.mkdir(parents=True,exist_ok=True)
    for name in args.only:
        dest=args.directory.absolute()/(name+'.json')
        if dest.exists() or dest.with_suffix('.log').exists():
            raise SystemExit('use a fresh filename for '+name)
        time.sleep(4)
        for _ in range(45):
            # This is a launch floor. The native cache also reserves 1 GiB
            # of reclaimable memory dynamically and backs off on compression.
            if (available_mib() or 0)>=4608:
                break
            time.sleep(2)
        else:
            raise SystemExit('insufficient headroom')
        print('Running',name,flush=True)
        subprocess.run([sys.executable, str(ROOT/'tools/bench.py'),'--port',str(args.port),
                        '--dflash2','--verify-mode','classic','--speed-only','--tokens','128','--repeat','1',
                        '--memory-mib','7488','--profile','--log-routes',
                        *TRIALS[name].split(),'--out',str(dest)],cwd=ROOT,check=True)
        capture=json.loads(dest.read_text())
        if not capture['within_budget'] or capture['speed']['decode_steps']!=127:
            raise SystemExit('incomplete trial or exceeded the memory limit')


if __name__=='__main__':
    main()
