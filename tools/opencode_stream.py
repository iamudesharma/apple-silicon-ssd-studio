"""Stream one or more prompts through an isolated OpenCode 1.x session on loopback."""
import argparse
import ast
import base64
from contextlib import contextmanager
import hashlib
from http.client import HTTPConnection
import json
import operator
from pathlib import Path
import re
import secrets
import select
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from check_opencode import FILES, TARGETS, configure, offline_env


FIXTURE = ('Read billing.py and test_billing.py using the read tool. Using the edit tool, '
           'fix only the wrong return expression in billing.py so the test passes. '
           'Leave the test unchanged. A separate verifier will check the file. '
           'Briefly explain the old and corrected totals and the change you made.')


def setup(root, args):
    cwd = root/'workspace'
    cwd.mkdir()
    options = SimpleNamespace(ctx=args.ctx, alias=TARGETS[args.model].alias,
                              debug_fixture=args.fixture, attach_fixture=False)
    cfg, _, _ = configure(options, f'http://127.0.0.1:{args.port}', cwd)
    cfg.update(lsp=False, formatter=False, snapshot=False, compaction=dict(auto=False, prune=False))
    provider = cfg['provider']['q4m1']
    provider['options'].update(timeout=args.timeout*1000, includeUsage=True)
    provider['models'][options.alias]['limit']['output'] = args.tokens
    agent = cfg['agent']['build']
    agent['temperature'] = 0
    if args.fixture:
        # OpenCode accepts relative and canonical permission patterns. Preserve
        # the default deny and only the entries for this one implementation.
        perm = cfg['permission']
        perm['edit'] = {p: rule for p, rule in perm['read'].items()
                        if p == '*' or Path(p).name == 'billing.py'}
        agent.update(prompt='Use only read and edit in this fixture. Never run code.', steps=6)
    config = root/'opencode.json'
    config.write_text(json.dumps(cfg))
    env = offline_env(root, config)
    env['OPENCODE_SERVER_PASSWORD'] = secrets.token_urlsafe(32)
    return cwd, env


class Local:
    """Only talk to our child. No proxy, redirect or remote server option."""
    def __init__(self, port, password):
        self.port = port
        self.auth = 'Basic '+base64.b64encode(('opencode:'+password).encode()).decode()

    @contextmanager
    def request(self, path, body=None, timeout=20):
        conn = HTTPConnection('127.0.0.1', self.port, timeout=timeout)
        try:
            payload = json.dumps(body).encode() if body is not None else None
            conn.request('POST' if payload else 'GET', path, payload,
                         {'Authorization': self.auth, 'Content-Type': 'application/json'})
            with conn.getresponse() as reply:
                if not 200 <= reply.status < 300:
                    raise RuntimeError(f'OpenCode {path} failed ({reply.status})')
                yield reply
        finally:
            conn.close()

    def call(self, path, body=None):
        with self.request(path, body) as reply:
            data = reply.read()
            return json.loads(data) if data else None


@contextmanager
def serve(cwd, env):
    exe = shutil.which('opencode')
    if not exe:
        raise RuntimeError('OpenCode CLI required')
    command = [exe, 'serve', '--pure', '--hostname', '127.0.0.1', '--port', '0']
    with subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=sys.stderr) as proc:
        try:
            if not select.select([proc.stdout], [], [], 20)[0]:
                raise TimeoutError('OpenCode did not start')
            line = proc.stdout.readline(1024).decode(errors='replace').strip()
            match = re.fullmatch(r'opencode server listening on http://127\.0\.0\.1:(\d+)', line)
            if not match:
                raise RuntimeError('Missing OpenCode localhost listener')
            yield Local(int(match[1]), env['OPENCODE_SERVER_PASSWORD'])
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


def events(reply):
    fields = []
    for line in reply:
        if line.startswith(b'data:'):
            fields.append(line[5:].strip())
        elif not line.strip() and fields:
            yield json.loads(b'\n'.join(fields))
            fields.clear()


def consume(stream, session, row, output, start, timeout):
    """Only print assistant text deltas. Full updates also include user and reasoning text."""
    assistants, visible = set(), set()
    for event in stream:
        elapsed = time.perf_counter()-start
        if elapsed > timeout:
            raise TimeoutError('OpenCode turn timed out')
        kind, props = event['type'], event['properties']
        if props.get('sessionID') != session:
            continue
        if kind in ('session.error', 'permission.asked', 'question.asked'):
            raise RuntimeError(f'OpenCode stopped on {kind}')
        if kind == 'message.updated':
            msg = props['info']
            if msg['role'] == 'assistant':
                assistants.add(msg['id'])
            elif msg['role'] == 'user':
                row['user_message'] = msg['id']
        elif kind == 'message.part.updated':
            part = props['part']
            if part['messageID'] not in assistants:
                continue
            if part['type'] == 'text' and not part.get('ignored') and not part.get('synthetic'):
                visible.add((part['messageID'], part['id']))
            if part['type'] == 'tool' and part['state']['status'] in ('completed', 'error'):
                state = part['state']
                tool = dict(tool=part['tool'], status=state['status'], seconds=elapsed,
                            path=state.get('input', {}).get('filePath'))
                # Completion events carry the client's own execution interval
                # in epoch milliseconds. Keep elapsed submission time separate.
                clock = state.get('time') or {}
                a, b = clock.get('start'), clock.get('end')
                if isinstance(a, int) and isinstance(b, int) and 0 <= a <= b:
                    tool['duration_ms'] = b-a
                row['tools'].append(tool)
        elif kind == 'message.part.delta' and props.get('field') == 'text':
            if (props['messageID'], props['partID']) not in visible:
                continue
            delta = props['delta']
            if not delta:
                continue
            # Do not pass terminal escape sequences through from a model.
            visible_text = re.sub(r'[\x00-\x08\x0b-\x1f\x7f-\x9f]', '', delta)
            output.write(visible_text)
            output.flush()
            sent = time.perf_counter()-start
            row['text'] += delta
            row['deltas'].append([sent, len(visible_text)])
            if visible_text.strip():
                row.setdefault('first_stdout_s', sent)
                row['last_stdout_s'] = sent
        elif kind == 'session.idle' and assistants:
            row['idle_s'] = elapsed
            return
    raise RuntimeError('Incomplete OpenCode event stream')


def reconcile(history, row, alias, *, allow_length=False):
    """Read only this turn's authoritative messages after OpenCode goes idle."""
    user = next((i for i, m in enumerate(history) if m['info']['id'] == row.get('user_message')), None)
    if user is None or user+1 == len(history):
        raise RuntimeError('Missing completed OpenCode turn')
    text = []
    for m in history[user+1:]:
        info = m['info']
        if (info['role'] != 'assistant' or info.get('error') or info['providerID'] != 'q4m1'
                or info['modelID'] != alias or not info.get('time', {}).get('completed')):
            raise RuntimeError('Unexpected or incomplete assistant message')
        row['steps'].append(dict(reason=info.get('finish'), tokens=info['tokens']))
        text.extend(p['text'] for p in m['parts'] if p['type'] == 'text'
                    and not p.get('ignored') and not p.get('synthetic'))
    row['matches'] = ''.join(text).strip() == row['text'].strip()
    usage = [s['tokens'] for s in row['steps']]
    row.update(input_tokens=sum(t['input'] for t in usage),
               cache_read_tokens=sum(t['cache']['read'] for t in usage),
               cache_write_tokens=sum(t['cache']['write'] for t in usage),
               output_tokens=sum(t['output'] for t in usage))
    # A diagnostic series can record a length cutoff and still test the
    # next prefix. The normal terminal client only accepts complete answers.
    reasons = ('stop', 'length') if allow_length else ('stop',)
    if not row['matches'] or 'first_stdout_s' not in row or row['steps'][-1]['reason'] not in reasons:
        raise RuntimeError('Missing, truncated or mismatched streamed answer')
    row['completed'] = True


def submit(api, result, prompt, timeout, output, *, start=None, allow_length=False):
    session, alias = result['session'], result['alias']
    row = dict(completed=False, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
               text='', deltas=[], steps=[], tools=[])
    result['turns'].append(row)
    if start is None:
        start = time.perf_counter()
    row['epoch'] = time.time()-(time.perf_counter()-start)
    path = '/session/'+session
    try:
        # Subscribe before sending. OpenCode's write tool shares edit permission,
        # so also hide write explicitly, without granting any positive overrides.
        with api.request('/event', timeout=timeout) as reply:
            stream = events(reply)
            if next(stream, {}).get('type') != 'server.connected':
                raise RuntimeError('No OpenCode event subscription')
            api.call(path+'/prompt_async', dict(agent='build', tools={'write': False},
                     model=dict(providerID='q4m1', modelID=alias), parts=[dict(type='text', text=prompt)]))
            consume(stream, session, row, output, start, timeout)
        reconcile(api.call(path+'/message'), row, alias, allow_length=allow_length)
        if not row['text'].endswith('\n'):
            print(file=output, flush=True)
    finally:
        row['wall_s'] = time.perf_counter()-start


def cases(source):
    """Recognize just the original function with a single two-name arithmetic expression."""
    if len(source) > 4096:
        return []
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return []
    for sign, fn in [('+', operator.add), ('*', operator.mul), ('-', operator.sub)]:
        for a, b in [('price', 'quantity'), ('quantity', 'price')]:
            allowed = FILES['billing.py'].replace('price + quantity', f'{a} {sign} {b}')
            if ast.dump(tree) == ast.dump(ast.parse(allowed)):
                checks = []
                for price, quantity in ((13, 7), (11, 0), (1, 8), (25, 4)):
                    args = dict(price=price, quantity=quantity)
                    actual = fn(args[a], args[b])
                    expected = price*quantity
                    checks.append(dict(**args, expected=expected, actual=actual, passed=actual == expected))
                return checks
    return []


def run_test(source, test):
    """Run only the fixed fixture after an exact syntax and byte-level check."""
    result = dict(executed=False, passed=False, returncode=None, timeout_s=5)
    # No comments (including encoding cookies), escapes, decorators or alternate
    # identifiers. Only the two allowed syntax trees can reach the subprocess.
    if (test != FILES['test_billing.py'].encode('ascii') or len(source) > 4096
            or not re.fullmatch(rb'[a-zA-Z_(),:* \t\r\n]+', source)):
        return result
    try:
        tree = ast.dump(ast.parse(source.decode('ascii')))
    except (SyntaxError, ValueError, RecursionError):
        return result
    allowed = [ast.dump(ast.parse(FILES['billing.py'].replace('price + quantity', expression)))
               for expression in ('price * quantity', 'quantity * price')]
    if tree not in allowed:
        return result
    # Use only the checked bytes, with no other files, bytecode or paths from
    # the agent workspace. The interpreter command never contains model text.
    command = ('import sys\nsys.path.insert(0, ".")\n'
               'from test_billing import test_total\ntest_total()\nprint("test_total passed")')
    with tempfile.TemporaryDirectory(prefix='q4-checked-') as private:
        (Path(private)/'billing.py').write_bytes(source)
        (Path(private)/'test_billing.py').write_bytes(test)
        try:
            proc = subprocess.run([str(Path(sys.executable).resolve()), '-I', '-S', '-B', '-c', command],
                                  cwd=private, env={}, stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, timeout=result['timeout_s'])
        except subprocess.TimeoutExpired:
            return dict(result, executed=True, timed_out=True)
        result.update(executed=True, returncode=proc.returncode,
                      stdout=proc.stdout, stderr=proc.stderr,
                      passed=proc.returncode == 0 and proc.stdout.strip() == 'test_total passed')
    return result


def verify_fixture(cwd, tools):
    if any((cwd/n).is_symlink() or not (cwd/n).is_file() or (cwd/n).stat().st_size > 4096 for n in FILES):
        raise RuntimeError('Missing or invalid fixture files')
    source, test = (cwd/'billing.py').read_bytes(), (cwd/'test_billing.py').read_bytes()
    changed = source.decode('utf-8')
    unchanged = test == FILES['test_billing.py'].encode('ascii')
    before, after = cases(FILES['billing.py']), cases(changed)
    reads, edited = set(), False
    for call in tools:
        file = (cwd/(call['path'] or '')).resolve()
        if call['status'] != 'completed':
            continue
        if call['tool'] == 'read' and file in {cwd/n for n in FILES}:
            reads.add(file.name)
        elif call['tool'] == 'edit' and file == cwd/'billing.py':
            edited = True
        else:
            raise RuntimeError('Unexpected fixture tool or path')
    test_result = run_test(source, test)
    return dict(original=FILES['billing.py'], edited=changed, tests_unchanged=unchanged, test=test_result,
                before=before, after=after, read=sorted(reads), edit_completed=edited,
                passed=bool(edited and reads == set(FILES) and unchanged and after and test_result['passed'] and
                            all(c['passed'] for c in after) and all(t['status']=='completed' for t in tools)))


def run(args, prompts, result, output):
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='q4-opencode-') as work:
        cwd, env = setup(Path(work).resolve(), args)
        with serve(cwd, env) as api:
            health = api.call('/global/health')
            if not health.get('healthy') or not health['version'].startswith('1.'):
                raise RuntimeError('OpenCode 1.x required')
            session = api.call('/session', {'title': 'Local M1 session'})
            result.update(version=health['version'], session=session['id'], startup_s=time.perf_counter()-start)
            for prompt in prompts:
                submit(api, result, prompt, args.timeout, output)
        if args.fixture:
            result['fixture'] = verify_fixture(cwd, result['turns'][0]['tools'])
        result.update(completed=True, passed=result.get('fixture', {}).get('passed', True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prompts', nargs='*', help='one quoted prompt per turn, or one prompt on stdin')
    parser.add_argument('--model', choices=TARGETS, default='qwen4')
    parser.add_argument('--port', type=int, default=8080, help='local provider or switch port')
    parser.add_argument('--ctx', type=int, default=16384)
    parser.add_argument('--tokens', type=int, default=512, help='output limit per model request')
    parser.add_argument('--timeout', type=int, default=900, help='seconds per turn')
    parser.add_argument('--fixture', action='store_true', help='read two temporary files and fix billing.py')
    parser.add_argument('--out', type=Path, help='new JSON file for timings, usage and visible answers')
    args = parser.parse_args()
    if not (1 <= args.port <= 65535 and 128 <= args.ctx <= 1048576
            and 1 <= args.tokens < args.ctx and args.timeout > 0):
        parser.error('invalid port, context, output limit or timeout')
    if args.fixture and args.prompts:
        parser.error('--fixture uses a fixed prompt')
    prompts = [FIXTURE] if args.fixture else args.prompts or [sys.stdin.read()]
    if any(not text.strip() for text in prompts):
        parser.error('a nonempty prompt is required')
    result = dict(alias=TARGETS[args.model].alias, port=args.port, ctx=args.ctx,
                  tokens=args.tokens, turns=[], completed=False, passed=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = args.out.open('x')
    try:
        run(args, prompts, result, sys.stdout)
    except (Exception, KeyboardInterrupt) as error:
        result['error'] = repr(error)
        print('OpenCode stream failed', result['error'], file=sys.stderr)
    finally:
        if args.out:
            with report:
                json.dump(result, report, indent=2)
                report.write('\n')
    if args.fixture:
        print('Fixture', 'passed' if result['passed'] else 'failed', file=sys.stderr)
    return int(not result['passed'])


if __name__ == '__main__':
    raise SystemExit(main())
