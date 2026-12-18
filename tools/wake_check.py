"""Hardware lifecycle probe. Simulate a jump only in the disposable proxy.
Never change the host clock, suspend the computer, or override a memory guard.
Run with tools/reliability.py --phase wake and an unused synthetic cache.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError

from bench import answer_budget, call, streaming
from peer_bench import family, usage
import switch


def exercise(base, model, pid, dest, data):
    from reliability import owned_reader, require
    url = base + switch.CHAT
    data['wake'] = results = dict(simulated_clock_jump_s=120, physical_sleep=False)
    trigger = dest/'jump'
    status = lambda: call(base+'/status', timeout=5)

    def warm(expected):
        require(streaming(url,model,strict=True).strip()=='OK','bad stream after start')
        state = status()
        require(state['starts']==expected and state['completed']==expected and
                state['wake_resets']==expected-1 and not state['errors'], 'unexpected request or replay')
        read = owned_reader(state,pid)
        before = read()
        require(before['metal']['healthy'] and before['memory_audit']['valid'] and
                before['memory_actual']['peak_bytes']>0,'failed audit')
        results.setdefault('launches',[]).append(dict(status=state,metal=before['memory_actual']))
        return family(state['launcher_pid']),read,before['scheduler']['prefill_units']

    def retired(pids, expected):
        end = time.monotonic()+50
        while time.monotonic()<end:
            state = status()
            if not state['busy'] and not state['active_model'] and not any(map(usage,pids)):
                results.setdefault('retired',[]).append(dict(pids=sorted(pids),status=state))
                require(state['wake_resets']==expected and state['starts']==expected and
                        state['completed']==expected and not state['errors'],'unexpected wake or replay')
                return
            time.sleep(.1)
        raise RuntimeError('worker did not retire after clock jump')

    def post(text):
        payload = answer_budget(dict(model=model,max_tokens=32,temperature=0,
            messages=[dict(role='user',content=text)]))
        try:
            call(url,payload,timeout=100)
            return 200
        except HTTPError as error:
            with error:
                return error.code

    first,_,_ = warm(1)
    trigger.touch(exist_ok=False)
    retired(first,1)
    second,read,units = warm(2)
    prompt = ''.join(f'Build record {i}: complete.\n' for i in range(1050))
    with ThreadPoolExecutor(max_workers=8) as tasks:
        active = tasks.submit(post,prompt+'Repeat only the last record.')
        end = time.monotonic()+50
        while time.monotonic()<end:
            live = read()
            if live['active_requests'] and live['scheduler']['prefill_units']>units:
                break
            time.sleep(.05)
        else:
            raise RuntimeError('did not observe prefill work')
        pending = [tasks.submit(post,f'What is {i} plus 12?') for i in range(7)]
        for _ in range(60):
            try:
                call(url,{},timeout=2)
            except HTTPError as error:
                with error:
                    if error.code==429:
                        results['overflow']=429
                        break
            time.sleep(.025)
        running = read()['active_requests']
        results['at_jump']=running
        require(results.get('overflow')==429 and len(running)==1 and
                running[0]['phase']=='prefill' and not running[0]['generated_tokens'] and
                all(not t.done() for t in [active,*pending]),'could not confirm prefill and seven waiters')
        trigger.touch(exist_ok=False)
        results['statuses'] = [t.result() for t in [active,*pending]]
        require(results['statuses']==[503]*8,'interrupted request was lost or replayed')
    retired(second,2)
    require(status()['cancelled']==8,'wrong number of cancellations')
    warm(3)


if __name__=='__main__':
    # Private test-only subclass. The normal supervisor, worker checks, real
    # clock and memory monitor continue to run with their original settings.
    marker = Path(sys.argv.pop(1))
    class JumpProbe(switch.Switch):
        def reap(self):
            if marker.is_file():
                marker.unlink()
                with self.clock_lock:
                    self.clock_offset -= 120
            super().reap()

    switch.Switch = JumpProbe
    switch.main()
