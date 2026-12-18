"""Measure the real OpenCode CLI against an isolated, guarded offline worker."""
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace
from urllib.error import HTTPError

from bench import call, request
from check_opencode import configure, offline_env
from prefix_bench import APPENDS, QUANTITIES, extend, score, swap_used_mib
from run import MODEL_ID


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def body_hash(body):
    return digest(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(',', ':')))


def track(event, row, elapsed):
    for field in ['timings', 'usage', 'metrics', 'error']:
        if event.get(field) is not None:
            row[field] = event[field]
    for choice in event.get('choices', []):
        if choice.get('finish_reason'):
            row['finish_reason'] = choice['finish_reason']
        text = (choice.get('delta') or {}).get('content')
        if text:
            if text.strip():
                row.setdefault('stream_visible_s', elapsed)
            row['stream_text'] = row.get('stream_text', '')+text


class Observer(BaseHTTPRequestHandler):
    """Only forwards one expected local chat, always to the guarded child."""
    def log_message(self, *args):
        pass

    def do_POST(self):
        job = self.server.job
        if self.path != '/v1/chat/completions' or not job or job.get('seen'):
            self.send_error(400)
            return
        length = int(self.headers.get('Content-Length', 0))
        if not 0 < length <= 4*1024**2:
            self.send_error(413)
            return
        job['seen'] = True
        row = job['row']
        def elapsed():
            return time.perf_counter()-job['start']
        row['request_s'] = elapsed()
        body = json.loads(self.rfile.read(length))
        if job.get('probe'):
            # Capture the actual client's envelope to calibrate input size.
            # Never forward this untimed request or substitute an answer.
            job['envelope'] = body
            self.send_error(400, 'Token counter calibration')
            return
        row['body_hash'] = body_hash(body)
        if (not body.get('stream') or body.get('model') != MODEL_ID
                or body['messages'] != job['expected']['messages']
                or body.get('tools') != job['expected'].get('tools')):
            row['error'] = 'client changed its messages, tools or model'
            self.send_error(400, row['error'])
            return
        row['client_params'] = {k:v for k,v in body.items() if k not in ('messages','tools')}
        body.update(temperature=0, seed=42, max_tokens=job['limit'],
                    cache_salt='opencode-'+str(row['length']), stream_options={'include_usage': True})
        row['forward_s'] = elapsed()
        try:
            with request(self.server.base+'/v1/chat/completions', body, timeout=3600) as reply:
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-cache')
                self.end_headers()
                for line in reply:
                    self.wfile.write(line)
                    if line.startswith(b'data:'):
                        payload = line[5:].strip()
                        if payload == b'[DONE]':
                            row['sse_done_s'] = elapsed()
                        else:
                            track(json.loads(payload), row, elapsed())
        except HTTPError as error:
            row['error'] = error.read(2048).decode(errors='replace')
            self.send_error(error.code)
        except Exception as error:
            row['error'] = repr(error)
        finally:
            job['done'].set()


class Client:
    def __init__(self, root, proxy, ctx, limit):
        self.root, self.proxy, self.limit = root, proxy, limit
        self.exe = shutil.which('opencode')
        if not self.exe:
            raise RuntimeError('OpenCode CLI required')
        self.cwd = root/'workspace'
        self.cwd.mkdir()
        options = SimpleNamespace(ctx=ctx, alias=MODEL_ID, debug_fixture=False)
        cfg, _, _ = configure(options, f'http://127.0.0.1:{proxy.server_port}', self.cwd)
        provider = cfg['provider']['q4m1']
        provider['models'][MODEL_ID]['limit']['output'] = limit
        provider['options']['timeout'] = 3600000
        cfg['compaction'] = {'auto': False, 'prune': False}
        cfg['agent']['build']['temperature'] = 0
        config = root/'opencode.json'
        config.write_text(json.dumps(cfg))
        self.env = offline_env(root,config)
        self.version = subprocess.check_output([self.exe, '--version'], env=self.env, cwd=self.cwd,
                                               timeout=20, text=True).strip()

    def submit(self, text, row, expected=None):
        job = self.proxy.job = dict(row=row, expected=expected, probe=expected is None,
                                    done=threading.Event(), limit=self.limit)
        args = [self.exe, 'run', '--pure', '--model', 'q4m1/'+MODEL_ID, '--title', 'Local build review']
        output = bytearray()
        def reader(stream):
            while block := os.read(stream.fileno(), 4096):
                if block.strip():
                    row.setdefault('stdout_s', time.perf_counter()-job['start'])
                output.extend(block)
        with (self.root/'stderr.log').open('wb') as log:
            job['start'] = time.perf_counter()
            with subprocess.Popen(args, cwd=self.cwd, env=self.env, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=log) as proc:
                listener = threading.Thread(target=reader, args=(proc.stdout,))
                listener.start()
                try:
                    proc.stdin.write(text.encode())
                    proc.stdin.close()
                    row['returncode'] = proc.wait(timeout=40 if job['probe'] else 3650)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                    listener.join(timeout=5)
        row['wall_s'] = time.perf_counter()-job['start']
        row['stdout'] = output.decode(errors='replace')
        row['stderr'] = (self.root/'stderr.log').read_text(errors='replace')[-2000:]
        self.proxy.job = None
        if not job.get('seen'):
            raise RuntimeError('OpenCode did not submit a chat '+row['stderr'])
        if job['probe']:
            return job['envelope']
        if not job['done'].wait(2) or row.get('error') or not row.get('sse_done_s'):
            raise RuntimeError('Incomplete client request '+str(row.get('error', row['stderr'])))


@contextmanager
def local_client(base, ctx, limit):
    with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(('127.0.0.1',0),Observer) as proxy:
        proxy.base = base
        proxy.job = None
        run = threading.Thread(target=proxy.serve_forever, daemon=True)
        run.start()
        try:
            yield Client(Path(tmp),proxy,ctx,limit)
        finally:
            proxy.shutdown()
            run.join()


def opencode(base, ctx, length, limit, data, save, fit_counted):
    with local_client(base, ctx, limit) as client:
        data['opencode_version'] = client.version
        marker = 'Calibrate the OpenCode input length.'
        probe = client.submit(marker, {})
        if (probe['messages'][-1] != {'role': 'user', 'content': marker} or
                probe.get('tools') or probe.get('max_tokens') != limit):
            raise RuntimeError('Unexpected OpenCode template, tools or output length')
        def envelope(text):
            return {**probe, 'messages': [*probe['messages'][:-1], {'role':'user','content':text}]}
        def count(text):
            return call(base+'/v1/chat/completions/count_tokens',envelope(text), timeout=180)['input_tokens']
        text, _, _ = fit_counted(count,length)
        planned = length
        for i, addition in enumerate((0, *APPENDS)):
            qty = QUANTITIES[i]
            planned += addition
            previous = text if addition else ''
            if addition:
                text = extend(previous,count,planned,qty)
            if count(text) != planned or not text.startswith(previous):
                raise RuntimeError('input length or prefix changed')
            row = dict(length=length, append=addition, qty=qty, planned=planned,
                       suffix=text[len(previous):], sha256=digest(text),
                       swap_before_mib=swap_used_mib(), before=call(base+'/status'))
            if not addition:
                row['template'] = envelope('')
            data['runs'].append(row)
            save()
            print('OpenCode submitting', planned, 'increment', addition, flush=True)
            client.submit(text, row, envelope(text))
            row.update(swap_after_mib=swap_used_mib(),after=call(base+'/status'))
            save()
            t = row['timings']
            m = row['metrics']
            usage = row['usage']
            n = usage['prompt_tokens']
            cached = usage['prompt_tokens_details']['cached_tokens']
            fresh = m['prefill']['tokens']
            row.update(prompt_tokens=n, cached=cached, fresh=fresh,
                       ttft_s=m['request_latency']['ttft_ms']/1000,
                       generation_tps=t['predicted_per_second'], output_tokens=usage['completion_tokens'],
                       correctness=score(row['stdout'], qty),
                       text_matches=row['stdout'].strip() == row.get('stream_text','').strip())
            save()
            if (row['returncode'] or 'stdout_s' not in row or n != planned or n != t['prompt_n']
                    or cached != t['cache_n'] or n != cached+fresh or (not addition and cached)
                    or not 0 < row['output_tokens'] <= limit
                    or any(row[side]['instance']['id'] != data['initial']['instance']['id']
                           for side in ['before','after'])):
                raise RuntimeError(f'client, worker, prompt or timing mismatch {t} prefill {fresh}')
            print(n, cached, fresh, round(row['ttft_s'],3),round(row['stdout_s'],3),
                  round(row['wall_s'],3),row['correctness'], flush=True)
