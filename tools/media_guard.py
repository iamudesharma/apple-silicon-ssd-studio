"""Shared admission and independent, whole-process monitoring for media jobs."""
from collections import deque
import ctypes
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from budgets import MIB, reclaimable_mib
from peer_bench import usage, family
from prepare_peer import BASE
from run import ROOT

GB=10**9
LIMITS={'low':5*GB,'balanced':6*GB,'performance':8*GB}
DISK_RESERVE=16*1024**3
ANIONEX_ID='anionex-q8-ssd'


class Interrupted(RuntimeError):
    pass


class UnreleasedWorker(RuntimeError):
    pass


def check_assets(kind,p):
    if not (ROOT/'.deps/media-env/bin/python').exists():
        raise RuntimeError('Run ./studio.sh install first.')
    if kind=='vectorize' and p.get('model')==ANIONEX_ID:
        from media_anionex import check_pair
        check_pair()
    if kind=='video':
        from media_download import check_install
        from media_wan import SHUTTRR
        if not (SHUTTRR/'shutter/families/wan/model').is_dir():
            raise ValueError('Missing Wan runtime. Run ./studio.sh install-video.')
        check_install()
    if kind=='generate' and p.get('model')=='nexora-vector-4bit':
        from media_download import NEXORA,NEXORA_MANIFEST,check_install
        check_install(NEXORA,NEXORA_MANIFEST)


def host():
    report=subprocess.check_output(['/usr/bin/vm_stat'],text=True,timeout=3,env={'LC_ALL':'C'})
    items=dict(re.findall(r'^(Swapouts|Swapins|Pages occupied by compressor|Pages wired down):\s*(\d+)',report,re.M))
    pressure=int(subprocess.check_output(['/usr/sbin/sysctl','-n','kern.memorystatus_vm_pressure_level'],timeout=3))
    def mib(k):
        return int(items[k])*os.sysconf('SC_PAGESIZE')/MIB
    return dict(available_mib=reclaimable_mib(report) or 0,pressure=pressure,
                compressed_mib=mib('Pages occupied by compressor'),wired_mib=mib('Pages wired down'),
                swapout_mib=mib('Swapouts'),swapin_mib=mib('Swapins'),
                disk_free=shutil.disk_usage(ROOT).free)


def check_host(state,first,history):
    if state['pressure']!=1 or state['available_mib']<768:
        raise MemoryError('macOS memory pressure or less than 768 MiB headroom. Retry on a quieter Mac.')
    if state['disk_free']<DISK_RESERVE:
        raise MemoryError('Stop to preserve 16 GiB free SSD space.')
    history.append(state['compressed_mib'])
    if (state['compressed_mib']-min(history)>=512 and
            (state['compressed_mib']>=4096 or state['available_mib']<1536)):
        raise MemoryError('Rapid memory compression. Retry with more free memory.')
    if state['swapout_mib']!=first['swapout_mib']:
        raise MemoryError('System swap-out detected. Wait for the Mac to recover.')


def plan(kind,p,available_mib,control=False):
    profile=p.get('profile','balanced')
    if profile=='automatic':
        cap=max(5*GB,min(8*GB,(available_mib-1024)*MIB))
    elif profile in LIMITS:
        cap=LIMITS[profile]
    else:
        raise ValueError('Unknown memory profile')
    if kind=='video':
        import media_wan
        estimate=media_wan.estimate_bytes(p,resident_control=control)
        if estimate>cap:
            raise MemoryError(f'Estimated {estimate/GB:.2f} GB exceeds the {cap/GB:.2f} GB budget. '
                              'Try 320x192, 9 frames or set vae_tile explicitly.')
        need=(estimate+MIB-1)//MIB+768
    elif kind=='vectorize' and p.get('model')==ANIONEX_ID:
        from media_anionex import ADMISSION
        need=ADMISSION
    elif kind=='generate':
        need=4608
    else:
        # An instruction requiring a model triggers a second admission just before loading it.
        need=1280
    if available_mib<need:
        raise MemoryError(f'Need {need} MiB available for {kind}. Mac has {available_mib} MiB. Retry later.')
    return cap


def io_counters():
    """Internal Apple SSD bytes. Includes unrelated reads, never added to process reads."""
    try:
        text=subprocess.check_output(['/usr/sbin/ioreg','-r','-c','IOBlockStorageDriver','-d','2','-w0'],
                                    text=True,timeout=3)
        for drive in text.split('+-o IOBlockStorageDriver'):
            if re.search(r'\+-o APPLE SSD .*<class IOMedia',drive):
                return int(re.search(r'"Bytes \(Read\)"\s*=\s*(\d+)',drive)[1])
    except (OSError,ValueError,TypeError,subprocess.SubprocessError):
        pass
    return None


def device():
    stats={}
    try:
        data=subprocess.check_output(['/usr/sbin/ioreg','-r','-c','AGXAccelerator','-d','1','-w0'],
                                     text=True,timeout=2)
        stats['gpu_pct']=int(re.search(r'"Device Utilization %"\s*=\s*(\d+)',data)[1])
    except (OSError,ValueError,TypeError,subprocess.SubprocessError):
        pass
    # Read the public NSProcessInfo thermalState without a PyObjC dependency.
    try:
        lib=ctypes.CDLL('/System/Library/Frameworks/Foundation.framework/Foundation')
        obj=ctypes.CDLL('/usr/lib/libobjc.A.dylib')
        for symbol in (obj.objc_getClass,obj.sel_registerName):
            symbol.restype=ctypes.c_void_p
            symbol.argtypes=[ctypes.c_char_p]
        send=ctypes.CFUNCTYPE(ctypes.c_long,ctypes.c_void_p,ctypes.c_void_p)(('objc_msgSend',obj))
        proc=send(obj.objc_getClass(b'NSProcessInfo'),obj.sel_registerName(b'processInfo'))
        if proc:
            stats['thermal_state']=send(proc,obj.sel_registerName(b'thermalState'))
    except (AttributeError,OSError):
        pass
    return stats


def stop_group(proc):
    """The disposable worker and all its children share a private process group."""
    def alive():
        proc.poll()
        try:
            os.killpg(proc.pid,0)
            return True
        except ProcessLookupError:
            return False
    for sig in (signal.SIGTERM,signal.SIGKILL):
        if not alive():
            break
        try:
            os.killpg(proc.pid,sig)
        except ProcessLookupError:
            break
        end=time.monotonic()+4
        while time.monotonic()<end and alive():
            time.sleep(.05)
    proc.wait(timeout=5)
    if alive():
        raise RuntimeError('Media worker group still running. Stop before loading another model.')


def supervise(kind,p,folder,cancel,progress,metrics,*,control=False,worker_program=None,min_available_mib=0):
    """Called with the Switch lock held and its previous worker retired."""
    with (BASE/'peer.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('A separate inference server owns the worker. Stop it first.') from None
        check_assets(kind,p)
        first=host()
        history=deque(maxlen=16)
        check_host(first,first,history)
        cap=plan(kind,p,first['available_mib'],control)
        if first['available_mib'] < min_available_mib:
            raise MemoryError(f'Need {min_available_mib} MiB available for the isolated worker.')
        metrics.update(cap_bytes=cap,host_before=first)
        if kind=='video':
            from media_wan import validate
            v=validate(p)
            if first['disk_free']<DISK_RESERVE+v['width']*v['height']*v['frames']*(10 if v['export_frames'] else 4):
                raise MemoryError('Insufficient disk for output plus the 16 GiB SSD reserve.')
        # An offline evaluation can supply a private interpreter and entry point.
        # Both come from the supervising program, never the HTTP job or model.
        exe,worker=worker_program or (ROOT/'.deps/media-env/bin/python',ROOT/'tools/media_worker.py')
        if kind=='vectorize' and p.get('model')==ANIONEX_ID:
            from media_anionex import PYTHON
            exe=PYTHON
        if cancel():
            raise Interrupted('Cancelled before launch')
        payload=folder/'request.json'
        if not payload.exists():
            payload.write_text(json.dumps(p))
        start_disk=io_counters()
        t=time.monotonic()
        cmd=[str(exe),'-B',str(worker),kind,str(folder),str(cap),str(os.getpid())]
        if control:
            cmd.append('--resident-control')
        env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
                 OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        for key in list(env):
            if key.startswith(('Q4_','LLAMA_ARG_','IMAGEIO_','PYTHONPATH','PYTHONHOME')):
                del env[key]
        process_reads={}
        cpu={}
        gpu=[]
        thermal=[]
        check_at=device_at=0
        parent=os.getpid()
        metrics.update(peak_physical_bytes=0,peak_worker_family_bytes=0,peak_rss_bytes=0,peak_sum_lifetime_bytes=0,
                       min_available_mib=first['available_mib'],max_compressed_mib=first['compressed_mib'])
        with (folder/'worker.log').open('x') as log, (folder/'samples.jsonl').open('x') as samples:
            proc=subprocess.Popen(cmd,env=env,cwd=ROOT,stdout=log,stderr=log,start_new_session=True,
                                  pass_fds=(lock.fileno(),))
            progress_file=folder/'progress.json'
            try:
                while True:
                    now=time.monotonic()
                    if cancel():
                        raise Interrupted('Cancelled')
                    running=proc.poll() is None
                    values=[]
                    child_high=0
                    worker_foot=0
                    for pid in family(proc.pid) | {parent}:
                        v=usage(pid,with_cpu=True)
                        if not v:
                            if pid==parent or (pid==proc.pid and proc.poll() is None):
                                raise RuntimeError('Process memory counters unavailable')
                            continue
                        values.append(v)
                        child_high+=v[1] if pid==parent else v[3]
                        if pid!=parent:
                            worker_foot+=v[1]
                            process_reads[pid]=max(process_reads.get(pid,0),v[2])
                            cpu[pid]=max(cpu.get(pid,0),v[4])
                    rss,foot,_,lifetime,_=map(sum,zip(*values))
                    metrics['peak_physical_bytes']=max(metrics['peak_physical_bytes'],foot)
                    metrics['peak_worker_family_bytes']=max(metrics['peak_worker_family_bytes'],worker_foot)
                    metrics['peak_rss_bytes']=max(metrics['peak_rss_bytes'],rss)
                    metrics['peak_sum_lifetime_bytes']=max(metrics['peak_sum_lifetime_bytes'],lifetime)
                    # An earlier coding worker's historical peak is not live media memory.
                    if max(rss,foot,child_high)>=cap-64*MIB:
                        raise MemoryError('Stopping at the media process limit reserve. Lower resolution or use fewer frames.')
                    if now>=check_at:
                        state=host()
                        metrics['min_available_mib']=min(metrics['min_available_mib'],state['available_mib'])
                        metrics['max_compressed_mib']=max(metrics['max_compressed_mib'],state['compressed_mib'])
                        row=dict(t=round(now-t,3),rss=rss,physical=foot,**state)
                        if now>=device_at:
                            dev=device()
                            row.update(dev)
                            if 'gpu_pct' in dev:
                                gpu.append(dev['gpu_pct'])
                            if 'thermal_state' in dev:
                                thermal.append(dev['thermal_state'])
                            device_at=now+2
                        print(json.dumps(row),file=samples,flush=True)
                        check_host(state,first,history)
                        check_at=now+.8
                    if progress_file.exists():
                        detail=json.loads(progress_file.read_text())
                        progress(detail['fraction'],detail['message'])
                    if not running:
                        break
                    time.sleep(.045)
            finally:
                finish=time.monotonic()
                try:
                    stop_group(proc)
                except (RuntimeError,OSError,subprocess.SubprocessError) as exc:
                    metrics.update(process_group_released=False,cleanup_s=time.monotonic()-finish,
                                   cleanup_error=f'{type(exc).__name__}: {exc}'[:240],
                                   worker_elapsed_s=finish-t)
                    raise UnreleasedWorker(f'Cannot verify release of group {proc.pid}. Shutting down.') from exc
                metrics.update(process_group_released=True,cleanup_s=time.monotonic()-finish,
                               worker_elapsed_s=finish-t,process_read_bytes=sum(process_reads.values()),
                               worker_cpu_pct=sum(cpu.values())/1e7/max(.001,finish-t),
                               gpu_device_mean_pct=sum(gpu)/len(gpu) if gpu else None,
                               max_thermal_state=max(thermal,default=None))
                last=host()
                metrics.update(host_after=last,swapout_delta_mib=last['swapout_mib']-first['swapout_mib'])
                disk=io_counters()
                if disk is not None and start_disk is not None and disk>=start_disk:
                    metrics['system_ssd_read_bytes']=disk-start_disk
                payload.unlink(missing_ok=True)
            check_host(last,first,history)
            result=folder/'metadata.json'
            if proc.returncode or not result.exists():
                failure=folder/'failure.json'
                if failure.is_file() and failure.stat().st_size<=4096:
                    metrics['svg_rejection']=json.loads(failure.read_text())
                error=folder/'error.txt'
                detail=error.read_text()[:800] if error.exists() else f'Media worker exited {proc.returncode}. See worker.log.'
                raise RuntimeError(detail)
            return json.loads(result.read_text())
