"""Qualify long prefixes and a three-turn coding workflow via OpenCode 1.x events."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import secrets
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

from bench import answer_budget, call, request, valid_decode_count
from dual_report import delta, number
import opencode_stream as client
from peer_models import TARGETS
from prefix_bench import APPENDS, QUANTITIES, extend, score, swap_used_mib
from prefix_opencode import body_hash, digest, track


CHAT = '/v1/chat/completions'
TIMEOUT = 3600


def require(test, message):
    if not test:
        raise RuntimeError(message)


def settings(body, salt):
    """Count exactly the normalized request that the observer will forward."""
    return answer_budget(dict(body, temperature=0, seed=42, cache_salt=salt,
                              stream_options=dict(include_usage=True)))


class Observer(BaseHTTPRequestHandler):
    """A single expected chat at a time. Never forward the calibration request."""
    disable_nagle_algorithm = True

    def log_message(self, *args):
        pass

    def do_POST(self):
        with self.server.lock:
            job = self.server.job
            if self.path != CHAT or not job:
                self.send_error(400)
                return
            if job.get('seen'):
                job['row']['error'] = 'Unexpected additional OpenCode completion request'
                self.send_error(400)
                return
            job['seen'] = True
        row = job['row']
        def elapsed():
            return time.perf_counter()-job['start']
        row['request_s'] = elapsed()
        try:
            size = int(self.headers.get('Content-Length', 0))
            require(0 < size <= 4*1024**2, 'Invalid client request size')
            body = json.loads(self.rfile.read(size))
            require(body.get('stream') is True and body.get('model') == job['alias']
                    and body.get('max_tokens') == job['limit'] and not body.get('tools'),
                    'OpenCode changed model, limit, tools or streaming')
            if 'marker' in job:
                require(body['messages'][-1] == dict(role='user', content=job['marker']),
                        'Unexpected OpenCode user message')
                job['template'] = body
                self.send_error(400, 'Calibration only')
                return
            require(body == job['expected'], 'OpenCode changed the expected envelope or prompt')
            row['body_hash'] = body_hash(body)
            payload = settings(body, job['salt'])
            row['forwarded_hash'] = body_hash(payload)
            row['forward_s'] = elapsed()
            with request(self.server.base+CHAT, payload, timeout=TIMEOUT) as reply:
                require(reply.headers.get_content_type() == 'text/event-stream', 'Expected SSE')
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream')
                self.send_header('Cache-Control','no-store')
                self.end_headers()
                row['headers_s'] = elapsed()
                done = False
                for line in reply:
                    if line.startswith(b'data:'):
                        require(not done, 'SSE data after DONE')
                        event = line[5:].strip()
                        if event == b'[DONE]':
                            done = True
                        else:
                            part = json.loads(event)
                            require(part.get('model') == job['alias'], 'Wrong response model')
                            track(part, row, elapsed())
                    self.wfile.write(line)
                    self.wfile.flush()
                    if done and not line.strip():
                        row.setdefault('sse_done_s', elapsed())
                require('sse_done_s' in row, 'Missing terminal SSE event')
        except Exception as error:
            row['error'] = repr(error)
            if 'headers_s' not in row:
                self.send_error(400, 'Observer rejected the request or upstream failed')
        finally:
            job['done'].set()


@contextmanager
def observer(base):
    require(re.fullmatch(r'http://127\.0\.0\.1:[0-9]{1,5}', base), 'Expected a loopback worker')
    with ThreadingHTTPServer(('127.0.0.1', 0), Observer) as proxy:
        proxy.base, proxy.job, proxy.lock = base, None, threading.Lock()
        thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        thread.start()
        try:
            yield proxy
        finally:
            proxy.shutdown()
            thread.join()


def send(api, proxy, alias, prompt, limit, row, **options):
    start = time.perf_counter()
    session = api.call('/session', dict(title='Local build review'))['id']
    row.update(session=session, session_s=time.perf_counter()-start)
    result = dict(alias=alias, session=session, turns=[])
    job = dict(row=row, alias=alias, start=start, limit=limit, done=threading.Event(), **options)
    with proxy.lock:
        proxy.job = job
    probe = 'marker' in job
    try:
        try:
            client.submit(api, result, prompt, 30 if probe else TIMEOUT+60,
                          io.StringIO() if probe else sys.stdout, start=start, allow_length=True)
        except RuntimeError:
            if not (probe and 'template' in job):
                raise
        require(job['done'].wait(5) and not row.get('error'), 'Incomplete observer exchange')
        if probe:
            return job['template']
    finally:
        with proxy.lock:
            proxy.job = None
        if result['turns']:
            row['turn'] = result['turns'][0]


def check(row, worker, limit):
    """Reject partial or inconsistent counters. Keep quality distinct from transport."""
    a, b = row['before'], row['after']
    t, m, u = row['timings'], row['metrics'], row['usage']
    turn = row['turn']
    n, cached, fresh = u['prompt_tokens'], u['prompt_tokens_details']['cached_tokens'], m['prefill']['tokens']
    outputs, steps = u['completion_tokens'], m['decode']['tokens']
    require(a['instance']['id'] == b['instance']['id'] == worker, 'Worker changed')
    require(delta(a,b,'requests.submitted') == delta(a,b,'requests.completed') == 1,
            'Missing or additional model requests')
    require(n == row['planned'] == t['prompt_n'] == fresh+cached and 0 <= cached < n and
            not m['cache']['deduplicated_tokens'], 'Prompt counts or deduplication changed')
    require(cached == t['cache_n'] == m['cache']['matched_tokens'] == delta(a,b,'cache.reused_tokens')
            and fresh == delta(a,b,'metrics.prefill_input_tokens'), 'Contradictory cache counters')
    require((0 < cached <= n-row['append']) if row['append'] else cached == 0,
            'Follow-up missed the prefix or cold request reused data')
    require(0 < outputs == t['predicted_n'] <= limit and valid_decode_count(t,m,steps) and
            u['total_tokens'] == outputs+n and number(m['request_latency']['ttft_ms'])
            and number(t['prompt_ms']) and t['prompt_ms'] > 0 and number(t['predicted_ms'])
            and (not steps or t['predicted_ms'] > 0), 'Invalid output or timing')
    reasoning = u.get('completion_tokens_details', {}).get('reasoning_tokens', 0)
    require(row['finish_reason'] in ('stop','length') and turn['completed'] and turn['matches']
            and len(turn['steps']) == 1 and not turn['tools']
            and turn['steps'][0]['reason'] == row['finish_reason']
            and turn['cache_read_tokens'] == cached and turn['input_tokens'] == fresh
            and turn['steps'][0]['tokens'].get('reasoning',0) == reasoning
            and turn['output_tokens']+reasoning == outputs and turn['prompt_sha256'] == row['sha256'],
            'OpenCode and server results differ')
    text = turn['text']
    require(not row.get('error') and text.strip() == row['stream_text'].strip(), 'Stream mismatch')
    first, wall = turn['first_stdout_s'], turn['wall_s']
    require(0 <= row['session_s'] <= row['request_s'] <= row['forward_s'] <= row['headers_s'] <=
            row['stream_visible_s'] <= first <= wall and row['stream_visible_s'] <=
            row['sse_done_s'] <= wall, 'Unordered timestamps')
    correctness = score(text,row['qty'])
    two_lines = len(text.strip().splitlines())==2 if row['append'] else None
    row.update(prompt_tokens=n, fresh=fresh, cached=cached, output_tokens=outputs, decode_steps=steps,
               first_batch_tokens=outputs-steps,
               ttft_s=m['request_latency']['ttft_ms']/1000, stdout_s=first, wall_s=wall,
               delivery_s=first-row['stream_visible_s'], visible_before_done=first<row['sse_done_s'],
               replay=fresh-row['append'] if row['append'] else None,
               end_to_end_tps=outputs/wall if wall else None,
               prefill_tps=fresh*1000/t['prompt_ms'],
               generation_tps=steps*1000/t['predicted_ms'] if steps else None,
               correctness=correctness,
               passed=all(correctness.values()) and two_lines is not False and row['finish_reason']=='stop',
               two_lines=two_lines)


def incremental(base, ctx, length, limit, data, save, fit_counted):
    require(length + sum(APPENDS) + limit <= ctx, 'Insufficient context for follow-ups')
    alias = data['model_id']
    worker = data['initial']['instance']['id']
    key = next(k for k,t in TARGETS.items() if t.alias == alias)
    session = dict(length=length, alias=alias, cache_salt='events-'+secrets.token_hex(16))
    data.setdefault('stream_sessions',[]).append(session)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='q4-events-') as tmp, observer(base) as proxy:
        args = SimpleNamespace(model=key, ctx=ctx, tokens=limit, fixture=False,
                               port=proxy.server_port, timeout=TIMEOUT)
        cwd, env = client.setup(Path(tmp).resolve(), args)
        with client.serve(cwd,env) as api:
            health = api.call('/global/health')
            require(health['healthy'] and health['version'].startswith('1.'), 'OpenCode 1.x required')
            session.update(version=health['version'], startup_s=time.perf_counter()-start)
            marker = 'Calibrate OpenCode input '+secrets.token_hex(12)
            start = time.perf_counter()
            sample = send(api,proxy,alias,marker,limit,{},marker=marker)
            def envelope(text):
                return dict(sample, messages=[*sample['messages'][:-1],dict(role='user',content=text)])
            session.update(calibration_s=time.perf_counter()-start, template=envelope(''))
            save()
            def count(text):
                body = settings(envelope(text),session['cache_salt'])
                return call(base+CHAT+'/count_tokens',body,timeout=180)['input_tokens']
            text, _, _ = fit_counted(count,length)
            planned = length
            for addition, qty in zip((0,*APPENDS),QUANTITIES,strict=True):
                previous = text if addition else ''
                planned += addition
                if addition:
                    text = extend(previous,count,planned,qty)
                require(text.startswith(previous) and count(text) == planned, 'Prefix or length changed')
                row = dict(length=length, append=addition, qty=qty, planned=planned,
                           suffix=text[len(previous):], sha256=digest(text),
                           swap_before_mib=swap_used_mib(), before=call(base+'/status'))
                data['runs'].append(row)
                save()
                require(row['before']['instance']['id']==worker,'Worker changed before submission')
                print('OpenCode events',alias,planned,'increment',addition,flush=True)
                try:
                    send(api,proxy,alias,text,limit,row,expected=envelope(text),salt=session['cache_salt'])
                    row.update(after=call(base+'/status'),swap_after_mib=swap_used_mib())
                    check(row,worker,limit)
                finally:
                    save()
                print('Cached',row['cached'],'fresh',row['fresh'],'visible',round(row['stdout_s'],3),
                      'complete',round(row['wall_s'],3),'passed',row['passed'],flush=True)


CODING = (
    'For ticket BILL-473, use the read tool to inspect billing.py and test_billing.py. '
    'Do not edit anything yet. Give the actual and expected totals in that order, '
    'as two numbers separated by a comma on the first line. Then explain the issue.',
    'Now use the edit tool to fix the return expression in billing.py only. Leave the '
    'test unchanged. Summarize the change. An independent verifier will run the test.',
    'Without using any tools, give the ticket ID from my first message and what '
    'invoice(19, 3) returns after your change. Reply only with TICKET-ID,number.',
)


def inspect_turn(cwd, result):
    """Check file state at each turn boundary, before the next prompt is sent."""
    turns = result['turns']
    turn = turns[-1]
    text, tools = turn['text'].strip(), turn['tools']
    def exact(files):
        return all(not (cwd/name).is_symlink() and (cwd/name).is_file() and
                   (cwd/name).stat().st_size==len(source.encode()) and
                   (cwd/name).read_bytes()==source.encode() for name,source in files.items())
    if len(turns)==1:
        read = {(cwd/(t['path'] or '')).resolve() for t in tools}
        checks = dict(read_both=read=={cwd/n for n in client.FILES} and
                      all(t['tool']=='read' and t['status']=='completed' for t in tools),
                      unchanged=exact(client.FILES),
                      totals=bool(re.search(r'(?<!\d)20\s*,\s*91(?!\d)', text)),
                      first_line=bool(re.fullmatch(r'20\s*,\s*91', text.partition('\n')[0].strip())))
    elif len(turns)==2:
        started = time.perf_counter()
        fixture = client.verify_fixture(cwd, turns[0]['tools']+tools)
        result.update(fixture=fixture, verification_s=time.perf_counter()-started)
        checks = dict(edit=any(t['tool']=='edit' and t['status']=='completed' for t in tools),
                      fixed=fixture['passed'])
    else:
        expected = {**client.FILES, 'billing.py':result['fixture']['edited']}
        checks = dict(no_tools=not tools, unchanged=exact(expected),
                      ticket_and_total=bool(re.fullmatch(r'BILL-473\s*,\s*57',text)))
    checks['tool_timing'] = all('duration_ms' in t for t in tools)
    turn.update(checks=checks, passed=all(checks.values()))


def coding_session(port, key, dest, ctx):
    """Exercise the same authenticated OpenCode session across three coding turns."""
    require(type(port) is int and 1<=port<=65535, 'Expected a loopback provider port')
    args = SimpleNamespace(model=key,ctx=ctx,tokens=512,fixture=True,port=port,timeout=900)
    result = dict(alias=TARGETS[key].alias, ctx=ctx, tokens=args.tokens, prompts=CODING,
                  turns=[], completed=False, passed=False)
    start = time.perf_counter()
    with Path(dest).open('x') as report:
        try:
            with tempfile.TemporaryDirectory(prefix='q4-coding-') as tmp:
                cwd, env = client.setup(Path(tmp).resolve(), args)
                with client.serve(cwd,env) as api:
                    health = api.call('/global/health')
                    require(health['healthy'] and health['version'].startswith('1.'), 'OpenCode 1.x required')
                    session = api.call('/session',dict(title='Invoice review'))
                    result.update(version=health['version'],session=session['id'],
                                  startup_s=time.perf_counter()-start)
                    for prompt in CODING:
                        client.submit(api,result,prompt,args.timeout,sys.stdout)
                        inspect_turn(cwd,result)
                    result.update(completed=True, passed=all(t['passed'] for t in result['turns']),
                                  total_s=time.perf_counter()-start)
        except Exception as error:
            result.update(error=repr(error),passed=False)
        finally:
            json.dump(result,report,indent=2)
            report.write('\n')
    return int(not result['passed'])
