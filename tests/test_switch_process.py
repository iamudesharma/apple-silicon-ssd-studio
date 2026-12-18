"""macOS process ownership and recovery test. All worker replies are synthetic."""
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import switch


# Worker looks up run_peer.py by path and the qualification runner independently
# discovers its listener from ps. Give it two real sessions and no model files.
LAUNCHER = '''
import os, signal, subprocess, sys, time

stopping = False
def stop(*args):
    global stopping
    stopping = True

signal.signal(signal.SIGTERM, stop)
parent = os.getppid()
child = subprocess.Popen([sys.executable, '-I', '-B', {fixture!r}, '--synthetic-child',
                          *sys.argv[1:]], cwd=os.path.dirname(__file__), start_new_session=True)
try:
    while not stopping and child.poll() is None and os.getppid()==parent:
        time.sleep(.01)
finally:
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
sys.exit(0 if stopping else child.returncode)
'''


class Synthetic(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def send_body(self, data, kind='application/json'):
        self.send_response(200)
        self.send_header('Content-Type',kind)
        self.end_headers()
        self.wfile.write(data.encode())

    def do_GET(self):
        if self.path=='/status':
            self.send_body(json.dumps(self.server.status))
        elif self.path=='/v1/models':
            self.send_body(json.dumps(dict(data=[dict(id=self.server.alias)])))
        else:
            self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path!=switch.CHAT or body['model']!=self.server.alias:
            self.send_error(400)
            return
        reply = dict(model=self.server.alias, id='synthetic', synthetic=True)
        if body.get('stream'):
            def event(**fields):
                return 'data: '+json.dumps(dict(reply,**fields))+'\n\n'
            choice = dict(index=0,delta=dict(role='assistant',content='OK'),finish_reason='stop')
            self.send_body(event(choices=[choice])+event(choices=[],usage=dict(completion_tokens=1))+
                           'data: [DONE]\n\n','text/event-stream')
        elif body.get('tools'):
            fn = dict(name='lookup',arguments=json.dumps(dict(filename='main.cpp')))
            msg = dict(role='assistant',tool_calls=[dict(id='synthetic',type='function',function=fn)])
            reply.update(choices=[dict(index=0,message=msg,finish_reason='tool_calls')])
            self.send_body(json.dumps(reply))
        else:
            self.send_error(400)


def synthetic_child():
    parent = os.getppid()
    key = sys.argv[sys.argv.index('--model')+1]
    port = int(sys.argv[sys.argv.index('--port')+1])
    target = switch.TARGETS[key]
    pid = os.getpid()
    with ThreadingHTTPServer((switch.HOST,port),Synthetic) as server:
        server.alias = target.alias
        # Protocol-shaped placeholders only, including a one-byte sentinel.
        server.status = dict(ready=True, maximum_context_tokens=16384,
            instance=dict(id=f'synthetic-{pid}',model=target.repo,pid=pid,synthetic=True),
            streamed_experts=dict(experts=target.blocks*target.experts,
                                  staging_bytes=293601280 if key=='qwen4' else 438304768),
            streamed_table=dict(table_bytes=11520258048),memory_audit=dict(valid=True),
            metal=dict(healthy=True),memory_actual=dict(peak_bytes=1,synthetic=True),
            requests={}, memory_pressure='synthetic',thermal_state='synthetic')
        server.timeout = .04
        crash = Path(f'exit-{pid}')
        deadline = time.monotonic()+30
        while os.getppid()==parent and time.monotonic()<deadline:
            if crash.exists():
                os._exit(23)  # The fixture exits itself. Never signal a PID from the wire.
            server.handle_request()


@unittest.skipUnless(sys.platform=='darwin' and os.getenv('Q4_TEST_OPENCODE_MOCK')=='1',
                     'opt-in macOS process and loopback integration')
class SwitchProcess(unittest.TestCase):
    def test_twenty_switches_wake_and_worker_exit(self):
        import switch_check
        router = switch.Switch(16384,'balanced')
        known = set()
        result = dict(samples=[],runs=[])
        with tempfile.TemporaryDirectory(prefix='q4-switch-process-') as tmp:
            launcher = Path(tmp)/'run_peer.py'
            launcher.write_text(LAUNCHER.format(fixture=str(Path(__file__).resolve())))
            with patch.object(switch,'LAUNCHER',launcher), \
                    patch.object(switch.Handler,'log_message',lambda *_:None), \
                    ThreadingHTTPServer((switch.HOST,0),switch.Handler) as proxy:
                proxy.switch = router
                base = f'http://{switch.HOST}:{proxy.server_port}'
                thread = threading.Thread(target=proxy.serve_forever,args=(.02,),daemon=True)
                thread.start()
                try:
                    with redirect_stdout(io.StringIO()):
                        switch_check.exercise(SimpleNamespace(pid=os.getpid()),base,result,known,switches=20)
                    self.assertEqual((result['switches'],result['requests'],len(known)),(20,42,42))
                    for row in result['runs']:
                        self.assertEqual(row['surviving_previous_pids'],[])
                        self.assertTrue(row['worker']['instance']['synthetic'])
                    with router.lock:
                        self.assertIsInstance(router.worker,switch.Worker)
                        self.assertEqual(router.worker.groups,set(result['runs'][-1]['pids']))
                        self.assertEqual(len(router.worker.groups),2)
                        # Emulate a clock discontinuity while the lock is busy.
                        router.clock_offset += 120
                        router.reap()
                        self.assertTrue(router.stale)
                    router.reap()
                    self.assertIsNone(router.worker)
                    self.assertEqual(router.wakes,1)
                    self.assertFalse(any(map(switch_check.usage,known)))

                    alias = result['runs'][-1]['model']
                    for expected in (22,23):
                        answer = switch_check.streaming(base+switch.CHAT,alias,strict=True)
                        self.assertEqual(answer,'OK')
                        with router.lock:
                            worker = router.worker
                            self.assertEqual(router.starts,expected)
                            self.assertEqual(worker.groups,{worker.proc.pid,worker.pid})
                            self.assertFalse(worker.groups & known)
                            known.update(worker.groups)
                        if expected==22:
                            (Path(tmp)/f'exit-{worker.pid}').touch()
                            self.assertEqual(worker.proc.wait(timeout=5),23)
                            router.reap()
                            self.assertIsNone(router.worker)
                            self.assertFalse(any(map(switch_check.usage,known)))
                    self.assertEqual((router.completed,router.cancelled,router.errors),(44,0,0))
                finally:
                    router.stopped = True
                    proxy.shutdown()
                    thread.join(timeout=2)
                    with router.lock:
                        router.close()
                    self.assertFalse(thread.is_alive())
                    self.assertFalse(any(map(switch_check.usage,known)))


if __name__=='__main__':
    if sys.argv[1:2]==['--synthetic-child']:
        synthetic_child()
    else:
        unittest.main()
