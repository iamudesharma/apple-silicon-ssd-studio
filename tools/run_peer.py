"""Serve the staged qwen4m1 engine offline on loopback with a process memory guard."""
from collections import deque
import fcntl
import os
import re
import shutil
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import time

from bench import call
from budgets import LauncherParser, MIB, PROFILES, available_mib, pressure_high, reclaimable_mib
from peer_bench import ID, family, usage
from peer_models import TARGETS, safe_context
from prepare_peer import BASE


def private_cache(root, *, metadata=False):
    """Refuse a shared, linked or unowned directory before any prompt is stored."""
    root=Path(os.path.abspath(root.expanduser()))
    if root.resolve()!=root:
        raise ValueError('use the real private cache path without symbolic links')
    meta=(BASE/'peer-metadata').resolve()
    if not metadata and (root==meta or root.is_relative_to(meta) or meta.is_relative_to(root)):
        raise ValueError('model metadata and prompt storage must be separate')
    root.mkdir(mode=0o700, exist_ok=True)
    info=root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid!=os.getuid() or stat.S_IMODE(info.st_mode)&0o077:
        raise ValueError('use a private prefix-cache directory owned by you with mode 0700')
    marker=root/'.q4m1-v1'
    if not marker.exists():
        if any(root.iterdir()):
            raise ValueError('prefix cache needs its own empty directory')
        marker.touch(mode=0o600,exist_ok=False)
    info=marker.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid() or info.st_nlink!=1
            or stat.S_IMODE(info.st_mode)&0o077):
        raise ValueError('invalid cache ownership marker')
    if not metadata:
        for entry in root.rglob('*'):
            info=entry.lstat()
            if (info.st_uid!=os.getuid() or stat.S_IMODE(info.st_mode)&0o077 or
                    not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode) and info.st_nlink==1)):
                raise ValueError('unexpected link, owner or permissions within prefix cache')
    return root


def launch_floor(args):
    """Include the measured launch peak and a reserve before paging in weights."""
    window=getattr(args,'ctx',16384)
    if args.model=='inkling':
        if window>135168:
            return 9800
        if window>66560:
            return 9400
        if window>32768:
            return 8192
        return 7424 if not args.inkling_trial_sha256 else 6912
    if window>65536:
        return 8960
    if window>32768:
        return 8192
    return 6656


def after_verification(owner, needed, timeout=15):
    # A scanner can leave its last read active for a short interval.
    # Never load on a single transient high sample, or after parent exit.
    deadline=time.monotonic()+timeout
    good=0
    while time.monotonic()<=deadline:
        if os.getppid()!=owner:
            raise SystemExit('Parent process exited during model verification')
        if not pressure_high() and (available_mib() or 0)>=needed:
            good+=1
            if good>=2:
                return
        else:
            good=0
        time.sleep(.5)
    raise SystemExit(f'Need normal pressure and {needed} MiB reclaimable after model verification')


def options():
    parser = LauncherParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--ctx', type=int, default=4096)
    parser.add_argument('--model', choices=TARGETS, default='qwen4')
    parser.add_argument('--inkling-file',type=Path,help='use the existing Inkling GGUF, default ~/Downloads')
    parser.add_argument('--inkling-trial-sha256',help='optional single-chunk prefill build pinned by its SHA-256')
    parser.add_argument('--kv-format',choices=('bf16','int8','nvfp4'),default='bf16')
    parser.add_argument('--thinking-budget',type=int,help='optional server default for reasoning tokens, 0 for answer-only tests')
    parser.add_argument('--disk-gib',type=int,help='SSD quota, default 8 for persistence or Qwen above 32K')
    parser.add_argument('--persistent-cache',action='store_true',help='keep compatible prefix checkpoints after exit')
    parser.add_argument('--cache-dir',type=Path,help='private prefix-cache directory, requires --persistent-cache')
    parser.add_argument('--allow-untested-context',action='store_true',help='allow unqualified windows for guarded research runs')
    parser.add_argument('--verify-rows', choices=('auto','all'), default='auto',
                        help='adaptive verification or the upstream fixed block size')
    parser.add_argument('--config', type=Path, help='TOML memory profile, also Q4_CONFIG')
    parser.add_argument('--memory-profile', choices=PROFILES, help='combined process limit, default balanced')
    parser.add_argument('--memory-mib', type=int, help='override the total process limit in MiB')
    parser.add_argument('--metal-mib','--metal-mb', dest='metal_mib', type=int,
                        help='Metal budget in MiB, also Q4_METAL_MIB, default 6144 Qwen or 8192 Inkling, capped by the profile')
    # The peer uses its own elastic expert store within the Metal budget.
    parser.set_defaults(cache_mib=None)
    args = parser.parse_args()
    if args.inkling_trial_sha256 is not None and (args.model!='inkling' or
            not re.fullmatch(r'[0-9a-f]{64}',args.inkling_trial_sha256)):
        parser.error('the Inkling trial requires --model inkling and the full lowercase trial SHA-256')
    if not 1 <= args.port <= 65535 or not 128 <= args.ctx <= 1048576:
        parser.error('--port must be 1..65535 and --ctx must be 128..1048576')
    if args.disk_gib is None:
        args.disk_gib=8 if args.persistent_cache or (args.ctx>32768 and args.model=='qwen4') else 0
    if args.cache_dir and not args.persistent_cache:
        parser.error('--cache-dir requires --persistent-cache')
    if args.persistent_cache:
        if not args.disk_gib:
            parser.error('--persistent-cache requires a positive disk quota')
        args.cache_dir=args.cache_dir or BASE/'prefix-cache'
    if not args.allow_untested_context and args.ctx>safe_context(args.model,args.kv_format,args.inkling_trial_sha256):
        parser.error('window exceeds the validated configuration. See docs/switching.md for supported context and KV options')
    if args.thinking_budget is not None and not 0<=args.thinking_budget<args.ctx:
        parser.error('--thinking-budget must be nonnegative and below the context length')
    if args.model=='inkling' and args.ctx>1010000:
        parser.error('the staged Inkling backend supports at most 1010000 positions')
    if not 0<=args.disk_gib<=64:
        parser.error('--disk-gib must be 0..64')
    if args.model=='inkling' and ((args.disk_gib and not args.persistent_cache) or args.kv_format=='nvfp4'):
        parser.error('Inkling needs resident active KV. Disk is only for persistent prefixes. Choose BF16 or explicit INT8 KV')
    if args.metal_mib is None:
        args.metal_mib = 8192 if args.model=='inkling' else 6144
    if not 0 < args.metal_mib <= 11000:
        parser.error('--metal-mib must be 1..11000')
    args.metal_mib = min(args.metal_mib, args.memory_mib-1024)
    if args.metal_mib <= 0:
        parser.error('leave 1024 MiB of the process limit for non-Metal allocations')
    return args


def release(port, members, model_id=ID):
    # Do not send a release to another process if the requested port was busy.
    base = f'http://127.0.0.1:{port}'
    try:
        status = call(base+'/status', timeout=.25)
        instance = status.get('instance', {})
        if (status.get('ready') and status.get('active_requests') == [] and not (status.get('weights') or {}).get('released')
                and instance.get('pid') in members and instance.get('model') == model_id):
            if call(base+'/v1/memory/release', {}, timeout=.25).get('released'):
                print('qwen4m1 released idle weights and cache', file=sys.stderr)
    except (OSError, ValueError):
        pass  # The engine can become busy again between the two calls.


def host_headroom(history, compression=None):
    """Use the same three consecutive five-second swap intervals as peer_bench."""
    try:
        report=subprocess.check_output(['/usr/bin/vm_stat'],text=True,timeout=3,env={'LC_ALL':'C'})
        pages=int(next(line.split()[1].rstrip('.') for line in report.splitlines()
                       if line.startswith('Swapouts:')))
    except (OSError,subprocess.SubprocessError,StopIteration,ValueError) as error:
        raise SystemExit('Stopping because host pressure counters are unavailable') from error
    if history and history[-1]>pages:
        raise SystemExit('Stopping because host swap counters reset')
    history.append(pages)
    free=reclaimable_mib(report)
    if compression is not None:
        match=re.search(r'^Pages occupied by compressor:\s*(\d+)',report,re.M)
        if not match:
            raise SystemExit('Stopping because host compression counters are unavailable')
        compression.append(int(match[1])*os.sysconf('SC_PAGESIZE')//MIB)
        if (len(compression)>=4 and compression[-1]-min(compression)>=512 and
                (compression[-1]>=4096 or (free or 0)<1536)):
            raise SystemExit('Stopping because compressed memory grew rapidly under pressure')
    if (pages-history[0])*os.sysconf('SC_PAGESIZE')>=384*MIB:
        raise SystemExit('Stopping because of a burst of macOS swap-outs')
    if len(history)==16:
        a,b,c,d=list(history)[::5]
        if a<b<c<d and (d-a)*os.sysconf('SC_PAGESIZE')>=128*MIB:
            raise SystemExit('Stopping because macOS is continuously swapping out pages')
    return free


def monitor(proc, args, stopped, owner=None):
    cap = args.memory_mib*MIB
    check_host = release_after = 0
    checked_stage = False
    last_complete = time.monotonic()
    startup_deadline = last_complete + 300
    swapouts = deque(maxlen=16)
    compression = deque(maxlen=16)
    initial_out = None
    while proc.poll() is None and not stopped:
        if owner is not None and os.getppid()!=owner:
            raise SystemExit('Parent process exited, releasing local model')
        now = time.monotonic()
        members = family(proc.pid)
        monitored = members | {os.getpid()}
        samples = [row for pid in monitored if (row := usage(pid))]
        if len(samples) == len(monitored):
            last_complete = now
        elif now-last_complete > 1:
            raise SystemExit('Stopping qwen4m1 because process measurements are unavailable')
        rss, footprint, _, peak = map(sum, zip((0, 0, 0, 0), *samples))
        if max(rss, footprint, peak) > cap:
            raise SystemExit(f'Stopping qwen4m1 at the combined {args.memory_mib} MiB process limit')
        if now >= check_host:
            check_host = now+1
            free = host_headroom(swapouts,compression)
            if args.inkling_trial_sha256:
                if initial_out is None:
                    initial_out = swapouts[-1]
                if free is None or free < 768 or (swapouts[-1]-initial_out)*os.sysconf('SC_PAGESIZE') > 384*MIB:
                    raise SystemExit('Stopping Inkling trial at the 768 MiB headroom or 384 MiB host swap-out limit')
            if free is None or free < 512:
                raise SystemExit('Stopping qwen4m1 because host headroom is unknown or below 512 MiB')
            if not checked_stage:
                try:
                    status = call(f'http://127.0.0.1:{args.port}/status', timeout=.25)
                except (OSError, ValueError):
                    status = {}
                if status.get('ready') and status.get('instance', {}).get('pid') in members:
                    TARGETS[args.model].check_ready(status,args.ctx)
                    if args.persistent_cache and (status.get('disk') or {}).get('persistent') is not True:
                        raise SystemExit('Persistent cache could not be opened. Check the directory, disk and locks')
                    checked_stage = True
                if not checked_stage and now >= startup_deadline:
                    raise SystemExit('Stopping qwen4m1 because full expert staging could not be verified')
            if now >= release_after and (free < 1024 or max(rss, footprint) > cap-256*MIB or pressure_high()):
                release(args.port, members, TARGETS[args.model].repo)
                release_after = now+5
            if args.disk_gib and shutil.disk_usage(args.cache_dir or BASE).free < 16*1024**3:
                raise SystemExit('Stopping to keep 16 GiB free for macOS')
        time.sleep(.1)


def shutdown(proc):
    # Give the frontend a chance to drain. A failed launcher can leave its
    # worker behind, so also check the private process group after leader exit.
    if proc.poll() is None:
        proc.terminate()
        try:
            # The persistent tier can spend 6 s writing and 2 s reclaiming,
            # then still needs time to sync and stop its process tree.
            proc.wait(timeout=18)
        except subprocess.TimeoutExpired:
            pass
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        for _ in range(20):
            proc.poll()
            os.killpg(proc.pid, 0)
            time.sleep(.1)
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def run(args):
    from prepare_peer import BASE
    # Kernel lock is automatically dropped when the launcher exits. Hold
    # it through worker cleanup so two models never occupy the pool at once.
    with (BASE/'peer.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Stop the running peer before loading another model')
        return run_locked(args,os.getppid())


def run_locked(args,owner):
    from prepare_peer import APP, BASE, DRAFT, INK_DRAFT, verify
    needed=launch_floor(args)
    if not usage(os.getpid()) or (available_mib() or 0)<needed or pressure_high():
        raise SystemExit(f'Need normal pressure, process counters and {needed} MiB reclaimable before loading {args.model}')
    target=TARGETS[args.model]
    verify(args.model)
    app=APP
    if args.inkling_trial_sha256:
        from prepare_inkling_trial import verify_trial
        app=verify_trial(expected_sha256=args.inkling_trial_sha256)
    path=target.validate(args.inkling_file,digest=bool(args.inkling_trial_sha256))
    if args.persistent_cache:
        args.cache_dir=private_cache(args.cache_dir)
    if args.disk_gib and shutil.disk_usage(args.cache_dir or BASE).free < (16+args.disk_gib)*1024**3:
        raise SystemExit('Insufficient SSD space for the KV quota plus 16 GiB free for macOS')
    # The release's content-checked assembly stores only model metadata
    # and links. A stable location makes its digest reusable after restart.
    metadata=private_cache(BASE/'peer-metadata',metadata=True)
    from peer_manifest import prepare
    prepare(target,path,metadata)
    after_verification(owner,needed)
    cmd = [str(app/'qwen4m1'), 'serve', '--model', target.repo, '--model-dir', str(path),
           '--served-model-name', target.alias, '--announce-served-name', '--draft-model',
           str(DRAFT if args.model=='qwen4' else INK_DRAFT),
           '--language-only', '--offline', '--no-webui', '--host', '127.0.0.1', '--port', str(args.port),
           '--max-concurrent-requests', '1', '--max-context', str(args.ctx), '--max-memory', f'{args.metal_mib}M',
           '--weights', 'original', '--kv-format', args.kv_format, '--state-format', 'fp32',
           '--cached-states', 'exact', '--activations', 'bf16', '--max-cache-disk',
           f'{args.disk_gib}GiB' if args.disk_gib else '0',
           '--default-reasoning-effort', 'off', '--shutdown-timeout', '0.1', '--verify-rows', args.verify_rows]
    if args.persistent_cache:
        cmd+=['--persistent-cache','--cache-dir',str(args.cache_dir)]
    if args.model=='qwen4':
        cmd+=['--ple-memory','64M']
    elif args.inkling_trial_sha256:
        # The original Inkling GGUF's measured floor includes full staging
        # and 128 places for each of the seven expert matrix layouts.
        cmd+=['--expert-memory','2768762384']
    if args.thinking_budget is not None:
        cmd+=['--thinking-token-budget',str(args.thinking_budget)]
    stopped = []
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda received, frame: stopped.append(received))
    with tempfile.TemporaryDirectory(dir=BASE, prefix='peer-serve-') as work:
        home = Path(work)
        (home/'tmp').mkdir()
        env = dict(PATH='/usr/bin:/bin:/usr/sbin:/sbin', HOME=work, TMPDIR=str(home/'tmp')+'/',
                   SPLASH_DATA_DIR=str(metadata), SPLASH_M1_RELEASE=str(APP/'frontend'),
                   HF_HOME=str(home/'hf'), HF_HUB_OFFLINE='1', Q4_M1_V2='0')
        cache='fixed floor, 1-chunk prefill trial' if args.inkling_trial_sha256 else 'automatic expert cache'
        print(f'qwen4m1 {target.alias} on http://127.0.0.1:{args.port}/v1, {args.resolved_memory_profile}, '
              f'{args.memory_mib} MiB process limit, {args.metal_mib} MiB Metal, {cache}',
              file=sys.stderr)
        proc = subprocess.Popen(cmd, env=env, cwd=work, start_new_session=True)
        try:
            monitor(proc, args, stopped, owner)
        finally:
            shutdown(proc)
    return 128+stopped[0] if stopped else proc.returncode


if __name__ == '__main__':
    try:
        sys.exit(run(options()))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, KeyError,TypeError) as error:
        sys.exit(str(error))
