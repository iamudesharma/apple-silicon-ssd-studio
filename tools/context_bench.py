"""Measure exact chat input sizes and selected single-slot API workflows.

python3 tools/context_bench.py --practical --out results/practical.json
python3 tools/context_bench.py --ctx 32768 --context-lengths 2048 4096 8192 16384 32768 \
    --tokens 16 --allow-shorter --out results/context.json
"""
import ast
import json
import os
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from urllib.error import HTTPError

from bench import WORKLOADS, call, counters, coverage, rates, request, resources, snapshot, wait_for_server
from run import MODEL_ID, ROOT, command, parser
from budgets import MIB, reclaimable_mib


PRACTICAL = ('history', 'structured', 'stream', 'tool', 'code', 'cancel')
CODE = '641783'
POLICY_NUMBERS = '5,1,1536'


def user(text):
    return dict(role='user', content=text)


def chat(messages, limit, **options):
    return dict(model=MODEL_ID, messages=list(messages), temperature=0, seed=42,
                max_tokens=limit, cache_prompt=False, **options)


def long_prompt(target, limit, count):
    """Fit a deterministic build log with the answer buried near its midpoint."""
    def build(rows, padding):
        lines = [f'Module {i:05d}: build and tests passed.\n' for i in range(rows)]
        lines.insert(rows//2, f'The deployment code is {CODE}.\n')
        text = ('Read this build log.\n' + ''.join(lines) + ' x'*padding +
                '\nWhat is the deployment code? Reply with the digits only.')
        return chat([user(text)], limit, stream=True, stream_options={'include_usage': True})

    # Ask the server to apply its own chat template, BOS and special-token rules.
    base = count(build(0, 0))
    step = (count(build(16, 0))-base)/16
    if target < base or step <= 0:
        raise ValueError(f'cannot fit retrieval prompt in {target} input tokens, minimum {base}')
    rows, padding = int((target-base)/step), 0
    for _ in range(12):
        payload = build(rows, padding)
        gap = target-count(payload)
        if gap == 0:
            return payload
        if padding+gap < 0:
            rows = max(0, rows-int(-gap/step)-1)
            padding = 0
        else:
            padding += gap
    raise ValueError(f'failed to tokenize to exactly {target} input tokens')


def source_prompt(target, limit, count):
    """Place a real cache-policy fragment amid local code. Fit the templated size exactly."""
    # Read an explicit set of project source files only. Never traverse the user's repository.
    engine = (ROOT/'src/engine.cpp').read_text()
    start = engine.index('    void adjust() {')
    end = engine.index('    uint64_t key(',start)
    policy = engine[start:end].strip()
    other = 'src/engine.cpp excerpts\n'+engine[:start]+engine[end:]
    for name in ('src/metal.mm','src/engine.hpp','src/bridge.cpp','kernels/iq.metal',
                 'kernels/moe.metal','kernels/q8_mv.metal','kernels/dense.metal',
                 'src/dflash.inc','tests/draft_rollback.cpp','tools/dense_hooks.py',
                 'tools/scratch_hooks.py','tools/context_report.py','tools/budgets.py'):
        other += '\n'+name+'\n'+(ROOT/name).read_text()
    question = ('Review the implementation of adjust() in src/engine.cpp. On the first line give '
                'only three comma-separated integers in this order: severe growth pause in seconds, '
                'mild growth pause in seconds, available-memory threshold for severe pressure in MiB. '
                'Then explain how eviction differs in those cases and propose three specific boundary '
                'tests with expected results for the maintainer.')

    def build(size, padding=0):
        mid = max(0,other.rfind('\n',0,size//2))
        text = ('Review these project excerpts.\n'+other[:mid]+'\n[Extract from src/engine.cpp]\n'+
                policy+'\n[End extract, continued excerpts]\n'+other[mid:size]+' x'*padding+'\n'+question)
        return chat([user(text)],limit)

    lo, hi = 0, len(other)
    while hi-lo>1:
        mid = (lo+hi)//2
        if count(build(mid)) <= target:
            lo = mid
        else:
            hi = mid
    padding = target-count(build(lo))
    if not 0 <= padding <= 16:
        raise ValueError(f'cannot fit local source in {target} tokens')
    payload = build(lo,padding)
    if count(payload)!=target:
        raise ValueError(f'failed to tokenize local source to {target} tokens')
    return payload


def stream(url, payload, timeout, started, cancel):
    """Time the first nonempty content delta, ignoring role and usage events."""
    chunks, result = [], {}
    with request(url, payload, timeout) as res:
        if res.headers.get_content_type() != 'text/event-stream':
            raise RuntimeError('expected text/event-stream')
        for line in res:
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                if not chunks or not result.get('finish_reason'):
                    raise RuntimeError('empty or unfinished SSE completion')
                result['message'] = dict(role='assistant', content=''.join(chunks))
                return result
            event = json.loads(data)
            if 'error' in event:
                raise RuntimeError(event['error'])
            for field in ('usage', 'timings'):
                if event.get(field):
                    result[field] = event[field]
            for item in event['choices']:
                if item.get('finish_reason'):
                    result['finish_reason'] = item['finish_reason']
                token = item['delta'].get('content')
                if token:
                    if not chunks:
                        result['ttft_s'] = time.perf_counter()-started
                        if cancel:
                            # Closing the response interrupts the live generation.
                            return dict(ttft_s=result['ttft_s'], first_content=token)
                    chunks.append(token)
    raise RuntimeError('missing SSE [DONE]')


def parse_json(value):
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return None


def square(text):
    # Match the requested function shape without executing any generated code.
    try:
        return ast.dump(ast.parse(text.strip())) == ast.dump(ast.parse('def square(x): return x*x'))
    except (SyntaxError, ValueError):
        return False


def practical(case, send, ctx, log, *, cancel_marker=b'cancel task, id_task ='):
    if case == 'history':
        msgs = [user('Remember deployment code 79124 for my next turn. Reply only OK.')]
        first = send('history_start', chat(msgs, 8))
        msgs += [first['message'], user('What was the deployment code? Reply with digits only.')]
        follow = send('history_followup', dict(chat(msgs, 12), cache_prompt=True))
        reused = follow['timings']['cache_n']
        return dict(acknowledged=first['output'].strip() == 'OK',
                    recall=follow['output'].strip() == '79124',
                    prefix_reused=reused >= first['input_tokens'])
    if case == 'structured':
        schema = dict(type='object', additionalProperties=False, required=['answer'],
                      properties={'answer': {'type': 'integer'}})
        fmt = dict(type='json_schema', json_schema=dict(name='result', strict=True, schema=schema))
        prompt = 'Return a JSON object with key "answer" and integer value equal to 6 times 7.'
        row = send(case, chat([user(prompt)], 32, response_format=fmt))
        result = parse_json(row['output'])
        return dict(exact_object=result == {'answer': 42} and type(result['answer']) is int)
    if case == 'stream':
        row = send(case, chat([user('Reply with only OK')], 6, stream=True,
                              stream_options={'include_usage': True}))
        return dict(exact_stream=row['output'].strip() == 'OK')
    if case == 'code':
        prompt = 'Write only Python source for def square(x) returning x*x. No Markdown or comments.'
        return dict(expected_ast=square(send(case, chat([user(prompt)], 48))['output']))
    if case == 'tool':
        params = dict(type='object', properties={'filename': {'type': 'string'}}, required=['filename'])
        tools = [dict(type='function', function=dict(name='lookup', description='Look up a file by name',
                                                     parameters=params))]
        msgs = [user('Call lookup for main.cpp. After the result, reply with only its line count in digits.')]
        first = send('tool_request', chat(msgs, 80, tools=tools, tool_choice='required'))
        msg = first['message']
        calls = msg.get('tool_calls') or []
        if len(calls) != 1 or calls[0].get('type') != 'function' or not calls[0].get('id'):
            return dict(valid_call=False, simulated_result_used=False)
        fn = calls[0]['function']
        if fn.get('name') != 'lookup' or parse_json(fn.get('arguments')) != {'filename': 'main.cpp'}:
            return dict(valid_call=False, simulated_result_used=False)
        msgs += [msg, dict(role='tool', tool_call_id=calls[0]['id'], content='{"line_count":73}')]
        reply = send('tool_followup', chat(msgs, 12, tools=tools, tool_choice='none'))
        return dict(valid_call=first['finish_reason'] == 'tool_calls',
                    simulated_result_used=reply['output'].strip() == '73')
    if case == 'cancel':
        offset = log.stat().st_size
        prompt = 'Count from 1 through 500 in order, one number per line. Do not stop early.'
        send('cancel', chat([user(prompt)], min(512, ctx-64), stream=True), cancel=True)
        recovery = send('recovery', chat([user('Reply with only OK')], 6))
        with log.open('rb') as f:
            f.seek(offset)
            cancelled = cancel_marker in f.read()
        return dict(server_logged_cancel=cancelled, recovered=recovery['output'].strip() == 'OK')
    raise ValueError(case)


def timeout_handler(signum, frame):
    raise TimeoutError('request exceeded wall time limit')


def watch_host(proc, finished, data):
    """Bound long sweeps under sustained system pressure, including between API responses."""
    window = []
    previous = None
    while proc.poll() is None and not finished.is_set():
        try:
            report = subprocess.check_output(['/usr/bin/vm_stat'], text=True, timeout=3, env={'LC_ALL':'C'})
            pages = int(next(line.split()[1].rstrip('.') for line in report.splitlines()
                             if line.startswith('Swapouts:')))
            room = reclaimable_mib(report)
            if room is None:
                raise ValueError('cannot measure headroom')
        except (OSError, subprocess.SubprocessError, StopIteration, ValueError):
            data['guard'] = 'host pressure counters unavailable'
        else:
            amount = max(0, pages-previous)*os.sysconf('SC_PAGESIZE') if previous is not None else 0
            previous = pages
            window = (window+[amount])[-3:]
            data['min_host_mib'] = min(room, data.get('min_host_mib', room))
            data['host_swapout_bytes'] = data.get('host_swapout_bytes', 0)+amount
            if room < 512:
                data['guard'] = 'less than 512 MiB reclaimable memory'
            elif len(window) == 3 and min(window)>0 and sum(window) >= 128*MIB:
                data['guard'] = 'host swapped out at least 128 MiB across three consecutive 5 s intervals'
        if 'guard' in data:
            proc.terminate()
            return
        finished.wait(5)


def execute(a):
    base = 'http://127.0.0.1:'+str(a.port)
    url = base+'/v1/chat/completions'
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('127.0.0.1', a.port))
        sock.listen()
    a.stats = True
    # Enable prefix caching only on the explicit history continuation.
    cmd, env = command(a)
    cmd += ['--timeout', str(a.timeout)]
    out, log = a.out, a.out.with_suffix('.log')
    out.parent.mkdir(parents=True, exist_ok=True)
    data = dict(settings=vars(a), completed=False, runs=[], checks={})

    def save():
        tmp = out.with_suffix('.partial')
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str)+'\n')
        os.replace(tmp, out)

    def count(payload):
        return call(url+'/input_tokens', payload, timeout=a.timeout)['input_tokens']

    def send(name, payload, cancel=False, requested=None, planned=None):
        nonlocal before, disconnected
        n = count(payload)
        if (planned is not None and n != planned) or n+payload['max_tokens'] > ctx:
            raise RuntimeError(f'invalid input length {n} in {ctx} token slot')
        row = dict(name=name, payload=payload, input_tokens=n)
        if requested is not None:
            row.update(requested_tokens=requested, planned_tokens=planned, expected=CODE)
        data['runs'].append(row)
        save()
        print(name, n, 'input tokens', flush=True)
        start = time.perf_counter()
        # urllib's timeout only bounds an idle read. Bound total stream time too.
        signal.alarm(a.timeout)
        try:
            if payload.get('stream'):
                row.update(stream(url, payload, a.timeout, start, cancel))
            else:
                result = call(url, payload, timeout=a.timeout)
                choice = result['choices'][0]
                row.update(message=choice['message'], finish_reason=choice['finish_reason'],
                           usage=result['usage'], timings=result['timings'])
        finally:
            signal.alarm(0)
            row['wall_s'] = time.perf_counter()-start
        if cancel:
            disconnected = time.perf_counter()
            save()
            return row
        row['output'] = row['message'].get('content') or ''
        t, usage = row['timings'], row['usage']
        if (n != usage['prompt_tokens'] or n != t['prompt_n']+t['cache_n']
                or (not payload['cache_prompt'] and t['cache_n'])
                or t['predicted_n'] != usage['completion_tokens']
                or not 0 < t['predicted_n'] <= payload['max_tokens']):
            raise RuntimeError(f'unexpected prompt or decode accounting for {name}: {t}, {usage}')
        stats = snapshot(log)
        last = data['final'] = row['cumulative'] = stats[-1]
        coverage(last)
        peak = max(last['peak_rss_bytes'], last['peak_footprint_bytes'])
        data['resources'] = resources(stats)
        data['under_8gb'] = peak < 8_000_000_000
        data['within_budget'] = peak <= a.memory_mib*2**20
        if not data['within_budget']:
            raise RuntimeError(f'process exceeded memory budget, peak {peak} bytes')
        row['speed'] = rates([t])
        if name == 'recovery':
            # Disconnect and recovery share a boundary. No generation count is
            # available for the cancelled stream, so keep this interval separate.
            elapsed = time.perf_counter()-cancel_started
            row['disconnect_to_recovery_s'] = start+row['wall_s']-disconnected
            row['cancel_and_recovery'] = counters(before, last, elapsed)
        else:
            if 'cpu_us' in before:
                row['cpu_pct'] = (last['cpu_us']-before['cpu_us'])/row['wall_s']/1e4
            prompt_end = before['engram_rows']+16*t['prompt_n']
            steps = t['predicted_n']-1
            proposed, accepted = t.get('draft_n', 0), t.get('draft_n_accepted', 0)
            cycles = sum(s['engram_rows'] > prompt_end for s in stats)
            # The verifier can accept EOS partway through its last batch. The
            # server counts the entire acceptance before stopping token emission.
            unused = cycles+accepted-steps
            if (not 0 <= accepted <= proposed or not 0 <= unused <= min(accepted, a.draft_width)
                    or (unused and row['finish_reason'] == 'length')
                    or last['engram_rows'] != prompt_end+16*(cycles+proposed)):
                raise RuntimeError(f'unexpected verifier or prompt row count for {name}')
            if a.dflash2:
                row['speculative'] = dict(proposed=proposed, accepted=accepted,
                                          cycles=cycles, unused_after_stop=unused)
            boundary = next(s for s in stats if s['engram_rows'] == prompt_end)
            coverage(boundary)
            if t['prompt_n']:
                row['prompt'] = counters(before, boundary, t['prompt_ms']/1000)
            if t['predicted_n'] > 1:
                row['decode'] = counters(boundary, last, t['predicted_ms']/1000)
        before = last
        print(name, row['speed'], 'cached', t['cache_n'], 'peak bytes', peak, flush=True)
        save()
        return row

    save()
    started = time.perf_counter()
    with log.open('w') as f:
        proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=f)
    previous = signal.signal(signal.SIGALRM, timeout_handler)
    finished = threading.Event()
    if a.watch_host:
        watch = threading.Thread(target=watch_host, args=(proc, finished, data))
        watch.start()
    try:
        wait_for_server(proc, base, log)
        data['startup_s'] = time.perf_counter()-started
        before = data['startup_counters'] = snapshot(log)[-1]
        coverage(before)
        props = call(base+'/props', timeout=a.timeout)
        data['slot_tokens'] = props['default_generation_settings']['n_ctx']
        ctx = min(a.ctx, data['slot_tokens'])
        for length in a.context_lengths:
            planned = min(length, ctx-a.tokens)
            if length > ctx or (planned != length and not a.allow_shorter):
                raise ValueError(f'{length} input tokens plus {a.tokens} output tokens exceed slot')
            payload = long_prompt(planned, a.tokens, count)
            name = f'context_{length}'
            row = send(name, payload, requested=length, planned=planned)
            data['checks'][name] = dict(exact_retrieval=row['output'].strip() == CODE)
            save()
        for label, prompt, tokens in WORKLOADS:
            if label in (a.workloads or []):
                row = send(label, chat([user(prompt)], tokens, stream=True, stream_options={'include_usage': True}))
                if label in ('cold', 'warm') and (row['input_tokens'] != 54 or row['timings']['predicted_n'] != 128):
                    raise RuntimeError('coding workload changed')
        disconnected = None
        for case in a.practical or []:
            cancel_started = time.perf_counter()
            data['checks'][case] = practical(case, send, ctx, log)
            print(case, data['checks'][case], flush=True)
            save()
        data['passed'] = all(all(c.values()) for c in data['checks'].values()) if data['checks'] else None
        data['completed'] = True
        print(out, 'passed', data['passed'], flush=True)
    except BaseException as e:
        data['error'] = f'{type(e).__name__}: {e}'
        if isinstance(e, HTTPError):
            data['http_error'] = e.read(2000).decode(errors='replace')
        raise
    finally:
        signal.signal(signal.SIGALRM, previous)
        finished.set()
        if a.watch_host:
            watch.join()
            if 'guard' in data:
                data['completed'] = False
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        save()


if __name__ == '__main__':
    p = parser()
    p.description = __doc__
    p.set_defaults(port=18090)
    p.add_argument('--out', type=Path, default=ROOT/'results/context.json')
    p.add_argument('--context-lengths', type=int, nargs='+', default=[], metavar='N',
                   help='exact templated input sizes, e.g. 2048 4096 8192 16384 32768')
    p.add_argument('--tokens', type=int, default=16, help='generation allowance per long prompt')
    p.add_argument('--allow-shorter', action='store_true',
                   help='explicitly permit shortening inputs to ctx minus tokens, recorded in JSON')
    p.add_argument('--practical', nargs='*', choices=PRACTICAL,
                   help='run all short workflows or only the selected cases')
    labels = [r[0] for r in WORKLOADS]
    p.add_argument('--workloads', nargs='*', choices=labels, help='run the same long-form generation cases as peer_bench')
    p.add_argument('--timeout', type=int, default=7200, help='request timeout in seconds')
    p.add_argument('--watch-host', action='store_true', help='stop long tests on low headroom or sustained host swap-outs')
    a = p.parse_args()
    if a.practical == []:
        a.practical = list(PRACTICAL)
    if a.workloads == []:
        a.workloads = labels
    if not (a.context_lengths or a.practical or a.workloads):
        p.error('select --context-lengths, --practical or --workloads')
    if a.out.suffix != '.json' or not 1 <= a.timeout <= 86400:
        p.error('use a .json output and timeout in 1..86400')
    if any(not 1 <= n <= a.ctx for n in a.context_lengths) or not 1 <= a.tokens <= a.ctx-64:
        p.error('input sizes must fit --ctx and --tokens must leave room for the prompt')
    if any(n+a.tokens > a.ctx for n in a.context_lengths) and not a.allow_shorter:
        p.error('increase --ctx, decrease input size or explicitly use --allow-shorter')
    if len(set(a.context_lengths)) != len(a.context_lengths) or len(set(a.practical or [])) != len(a.practical or []):
        p.error('choose each input size and workflow once')
    execute(a)
