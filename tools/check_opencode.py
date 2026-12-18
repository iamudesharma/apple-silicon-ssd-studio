"""Test OpenCode 1.x in a fresh home with a loopback provider and optional two-file fixture."""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from bench import call, coverage, resources, snapshot, wait_for_server, worker_log_counts
from run import MODEL_ID, ROOT, command, parser
from peer_models import TARGETS

FILES = {
    'billing.py': 'def invoice(price, quantity):\n    return price + quantity\n',
    'test_billing.py': 'from billing import invoice\n\ndef test_total():\n    assert invoice(13, 7) == 91\n',
}


def configure(opts, base, cwd):
    template = 'opencode.16k.v1.json' if opts.ctx == 16384 else 'opencode.v1.json'
    cfg = json.loads((ROOT/'examples'/template).read_text())
    provider = cfg['provider']['q4m1']
    provider['options']['baseURL'] = base+'/v1'
    spec = provider['models'].pop(MODEL_ID)
    provider['models'][opts.alias] = spec
    spec['name'] = opts.alias
    cfg['model'] = 'q4m1/'+opts.alias
    limits = spec['limit']
    limits.update(context=opts.ctx, output=min(limits['output'], opts.ctx//4))
    cfg['enabled_providers'] = ['q4m1']
    cfg['permission'] = {'*': 'deny'}
    build = {'prompt': 'Answer the question directly.'}
    cfg['agent'] = {'build': build, 'title': {'disable': True}, 'summary': {'disable': True}}
    prompt = 'What is 27 + 15? Reply with the number only.'
    inputs = []
    if opts.debug_fixture:
        for name, source in FILES.items():
            (cwd/name).write_text(source)
        prompt = ('Read the two files billing.py and test_billing.py with your read tool. '
                  'Give the actual numeric result of the failing test, its expected numeric value, '
                  'and the corrected Python return statement. Only those three items.')
        build['steps'] = 5  # allow separate reads, a retry and the final answer
        if opts.attach_fixture:
            build['prompt'] = 'Inspect the attached source files. Respond concisely without tools.'
            prompt = prompt.replace(' with your read tool', ' attached to this message')
            inputs = ['--file', 'billing.py', '--file', 'test_billing.py', '--']
        else:
            build['prompt'] = 'Read the requested files using the read tool. Diagnose the bug from the code. Do not edit files.'
            # On macOS the temporary directory can start with /var, while
            # OpenCode 1.18.33 matches private/var/... without a leading slash.
            # Cover both spellings without allowing any other file or tool.
            reads = {'*': 'deny'}
            for name in FILES:
                reads[name] = 'allow'
                for path in (cwd/name, (cwd/name).resolve()):
                    reads[str(path)] = reads[str(path).lstrip('/')] = 'allow'
            cfg['permission']['read'] = reads
    return cfg, prompt, inputs


def client(exe, opts, cwd, env, prompt, inputs, diagnostics):
    events_path = diagnostics/'events.jsonl'
    client_log = diagnostics/'opencode.log'
    args = [exe, 'run', '--pure', '--model', 'q4m1/'+opts.alias, '--title', 'Local API check',
            '--format', 'json', '--print-logs', '--log-level', 'INFO', *inputs, prompt]
    started = time.perf_counter()
    # Direct file descriptors preserve complete events and any partial last
    # line if the client stalls between a tool call and a subsequent turn.
    with events_path.open('wb') as stdout, client_log.open('wb') as stderr:
        try:
            proc = subprocess.run(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                  stdout=stdout, stderr=stderr, timeout=opts.timeout)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = None
    wall = time.perf_counter()-started
    events = []
    malformed = 0
    for line in events_path.read_text(errors='replace').splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if isinstance(event, dict):
            events.append(event)
    response = ''.join(e['part']['text'] for e in events if e.get('type') == 'text')
    calls = [e['part'] for e in events if e.get('type') == 'tool_use']
    steps = [e['part'] for e in events if e.get('type') == 'step_finish']
    errors = [e.get('error') for e in events if e.get('type') == 'error']
    complete = code == 0 and not errors and not malformed and bool(response.strip())
    matched = response.strip() == '42'
    result = dict(response=response, wall_s=wall, returncode=code, timed_out=code is None,
                  timeout_s=opts.timeout, completed=complete, diagnostics=str(diagnostics),
                  malformed_lines=malformed, errors=errors,
                  steps=[dict(reason=s.get('reason'), tokens=s.get('tokens')) for s in steps])
    if opts.debug_fixture:
        names = [Path(p['state']['input'].get('filePath', '')).name for p in calls
                 if p.get('tool') == 'read' and p['state']['status'] == 'completed']
        failed = [p['state'].get('error') for p in calls if p['state']['status'] == 'error']
        result.update(completed_reads=names, tool_errors=failed,
                      fixture_mode='attachments' if opts.attach_fixture else 'read tools')
        matched = ((not calls if opts.attach_fixture else set(names) == set(FILES))
                   and bool(re.search(r'\b20\b', response)) and bool(re.search(r'\b91\b', response))
                   and bool(re.search(r'\breturn\s+price\s*\*\s*quantity\b', response)))
    result['passed'] = complete and matched
    return result


def peer_command(opts):
    argv = [sys.executable, str(ROOT/'tools/run_peer.py'), '--ctx', str(opts.ctx), '--port', str(opts.port),
            '--memory-mib', str(opts.memory_mib), '--model', opts.peer_model]
    for option in ('metal_mib', 'thinking_budget'):
        value = getattr(opts, option)
        if value is not None:
            argv.extend(['--'+option.replace('_', '-'), str(value)])
    return argv


def peer_snapshot(base, server, opts):
    from peer_bench import family, usage
    status = call(base+'/status', timeout=10)
    # A short-lived vm_stat helper can disappear between the PID walk and
    # proc_pid_rusage. Retry the whole sample rather than count a partial tree.
    for _ in range(3):
        pids = family(server.pid)
        values = {pid: usage(pid, with_cpu=True) for pid in pids}
        if all(values.values()):
            break
    else:
        raise RuntimeError('incomplete peer process counters')
    if server.poll() is not None or not status.get('ready') or status['instance']['pid'] not in pids:
        raise RuntimeError('peer not ready or outside the monitored server family')
    TARGETS[opts.peer_model].check_ready(status, opts.ctx)
    for i, key in enumerate(('rss_bytes', 'footprint_bytes', 'disk_bytes', 'lifetime_peak_bytes', 'cpu_ns')):
        status['process_'+key] = {pid: row[i] for pid, row in values.items()}
    return status


def delta(a, b, *path):
    for key in path:
        if not isinstance(a, dict) or not isinstance(b, dict):
            return None
        a, b = a.get(key), b.get(key)
    if type(a) in (int, float) and type(b) in (int, float) and 0 <= a <= b:
        return b-a


def peer_totals(result):
    a, b = result['before'], result['after']
    if a['instance']['id'] != b['instance']['id']:
        raise RuntimeError('peer changed during the OpenCode session')
    requests = {k: delta(a, b, 'requests', k) for k in
                ('submitted', 'completed', 'cancelled', 'failed', 'timed_out')}
    count = requests['completed']
    result.update(requests_completed=count, requests=requests,
                  metal_limit_bytes=b['memory_plan']['budget']['configured_memory_limit_bytes'],
                  peak_metal_bytes=b['memory_actual']['peak_bytes'],
                  thermal_state=b['thermal_state'], memory_pressure=b['memory_pressure'])
    if (not count or count != requests['submitted'] or b.get('active_requests') or
            any(requests[k] != 0 for k in ('cancelled', 'failed', 'timed_out'))):
        result.update(completed=False, passed=False)
        return

    def per(n, d):
        return n/d if n is not None and d else None

    def process_delta(key):
        x, y = a[key], b[key]
        if x and x.keys() == y.keys() and all(y[p] >= x[p] for p in x):
            return sum(y.values())-sum(x.values())

    # Status counts all emitted tokens. Treat each request's first token as
    # prefill and use elapsed decode cycles, excluding speculative proposals.
    output = delta(a, b, 'metrics', 'decode_output_tokens')
    steps = output-count if output is not None and output >= count else None
    prefill = delta(a, b, 'metrics', 'prefill_input_tokens')
    prefill_ms = delta(a, b, 'metrics', 'prefill_wall_ms')
    decode_ms = delta(a, b, 'metrics', 'decode_cycle_ms')
    elapsed = result['wall_s']
    result['timings'] = dict(
        output_tokens=output, decode_steps=steps, prefill_tokens=prefill,
        prefill_wall_ms=prefill_ms, decode_cycle_ms=decode_ms,
        prefill_gpu_ms=delta(a, b, 'model_timing', 'prefill', 'total_gpu_ms'),
        decode_gpu_ms=delta(a, b, 'model_timing', 'decode', 'total_gpu_ms'),
        prefill_tps=per(prefill, prefill_ms/1000 if prefill_ms else None),
        generation_tps=per(steps, decode_ms/1000 if decode_ms else None),
        end_to_end_tps=per(output, elapsed),
        mean_http_ttft_s=per(delta(a, b, 'latency', 'http_ttft', 'sum'),
                             delta(a, b, 'latency', 'http_ttft', 'count')),
        cpu_pct=per(process_delta('process_cpu_ns'), elapsed*1e7))
    reads = process_delta('process_disk_bytes')
    storage = result['storage'] = dict(
        process_read_bytes=reads, process_read_bytes_per_s=per(reads, elapsed),
        weights_read_bytes=delta(a, b, 'disk', 'weights_read_bytes'),
        kv_read_bytes=delta(a, b, 'disk', 'spilled_kv_read_bytes'),
        kv_write_bytes=delta(a, b, 'disk', 'written_by', 'kv_demotions'),
        reused_tokens=delta(a, b, 'cache', 'reused_tokens'))
    for phase in ('prefill', 'decode'):
        routed = delta(a, b, 'streamed_experts', phase, 'routed')
        misses = delta(a, b, 'streamed_experts', phase, 'read')
        hits = routed-misses if routed and misses is not None and misses <= routed else None
        storage[phase] = dict(
            expert_read_bytes=delta(a, b, 'streamed_experts', phase, 'read_bytes'),
            routed=routed, read=misses, expert_hit_rate=per(hits, routed),
            engram_hit_rate=per(delta(a, b, 'streamed_table', phase, 'hit_rows'),
                                delta(a, b, 'streamed_table', phase, 'unique_rows')))


def request_timings(log):
    """Keep the frontend's reported per-request rates separate from aggregate counters."""
    text = log.read_text(errors='replace')
    first = dict(re.findall(r'TTFT of request (\d+): (\d+(?:\.\d+)?) ms', text))
    rows = []
    for match in re.finditer(r'Done · request (\d+) · input ([\d,]+) · cached ([\d,]+)'
                             r'.*? · output ([\d,]+)(.*)', text):
        request, n, cached, output, tail = match.groups()
        speed = re.search(r'(\d+(?:\.\d+)?) tok/s', tail)
        rows.append(dict(request=int(request), input_tokens=int(n.replace(',', '')),
                         cached_tokens=int(cached.replace(',', '')), output_tokens=int(output.replace(',', '')),
                         ttft_ms=float(first[request]) if request in first else None,
                         reported_generation_tps=float(speed[1]) if speed else None))
    return rows


def finish_peer(result, log):
    try:
        counts = worker_log_counts(log)
    except ValueError:
        counts = {'missing_log': True}
    result.update(counts)
    result['request_timings'] = request_timings(log)
    if result['samples']:
        peaks = dict(zip(result['sample_fields'][1:], map(max, list(zip(*result['samples']))[1:])))
        result.update(peaks=peaks, peak_footprint_bytes=peaks['footprint_bytes'], peak_rss_bytes=peaks['rss_bytes'])
    result['min_headroom_mib'] = min((n for n in result['headroom_mib'] if n is not None), default=None)
    pages = result['vm_pages']
    for name, key in [('Swapins', 'host_swapin_bytes'), ('Swapouts', 'host_swapout_bytes')]:
        change = delta(pages[0], pages[-1], name) if len(pages) >= 2 else None
        result[key] = change*result['page_size'] if change is not None else None
    if any(counts.values()) or result.get('guard') or not result['samples'] or 'after' not in result:
        result.update(completed=False, passed=False)


def offline_env(root, config):
    td = str(root)
    return dict(PATH=os.environ['PATH'], HOME=td, TMPDIR=td,
               XDG_CONFIG_HOME=str(root/'config'), XDG_DATA_HOME=str(root/'data'),
               XDG_STATE_HOME=str(root/'state'), XDG_CACHE_HOME=str(root/'cache'),
               OPENCODE_CONFIG=str(config), OPENCODE_DISABLE_AUTOUPDATE='1',
               OPENCODE_DISABLE_MODELS_FETCH='1', OPENCODE_DISABLE_DEFAULT_PLUGINS='1',
               OPENCODE_DISABLE_LSP_DOWNLOAD='1', OPENCODE_DISABLE_PROJECT_CONFIG='1',
               npm_config_offline='true', npm_config_audit='false', npm_config_fetch_retries='0')


def check():
    exe = shutil.which('opencode')
    if not exe:
        raise SystemExit('OpenCode 1.x CLI required')
    args = parser()
    args.add_argument('--out', type=Path, default=ROOT/'results/opencode.json')
    args.add_argument('--debug-fixture', action='store_true', help='use read tools on a temporary two-file project')
    args.add_argument('--attach-fixture', action='store_true', help='attach both files with all tools disabled')
    args.add_argument('--timeout', type=int, help='CLI wall time limit in seconds (fixture 900, smoke 240)')
    args.add_argument('--peer', action='store_true', help='check the optional qwen4m1 server with the same OpenCode config')
    args.add_argument('--metal-mib', type=int, help='Metal limit for the optional peer in MiB')
    args.add_argument('--peer-model',choices=TARGETS,default='qwen4')
    args.add_argument('--thinking-budget', type=int, help='optional peer thinking token budget')
    opts = args.parse_args()
    if not opts.peer and opts.peer_model!='qwen4':
        args.error('Inkling requires --peer')
    opts.alias = TARGETS[opts.peer_model].alias
    if opts.metal_mib is not None and not opts.peer:
        args.error('--metal-mib requires --peer')
    if opts.thinking_budget is not None and (not opts.peer or not 0 <= opts.thinking_budget < opts.ctx):
        args.error('--thinking-budget requires --peer and a nonnegative value below the context length')
    opts.debug_fixture |= opts.attach_fixture
    if opts.timeout is None:
        opts.timeout = 900 if opts.debug_fixture else 240
    if opts.timeout <= 0 or opts.out.suffix != '.json':
        args.error('expected a positive timeout and JSON output path')
    opts.stats = True
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        opts.port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{opts.port}'
    if opts.peer:
        from peer_bench import measure, wait_for_peer
        argv = peer_command(opts)
        server_env = None
    else:
        argv, server_env = command(opts)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cwd = root/'workspace'
        cwd.mkdir()
        cfg, prompt, inputs = configure(opts, base, cwd)
        config = root/'opencode.json'
        config.write_text(json.dumps(cfg))
        env = offline_env(root, config)
        version = subprocess.check_output([exe, '--version'], cwd=cwd, env=env, text=True, timeout=20).strip()
        if not version.startswith('1.'):
            raise SystemExit('OpenCode 1.x required, found '+version)
        help_text = subprocess.check_output([exe, 'run', '--help'], cwd=cwd, env=env, text=True,
                                            stderr=subprocess.STDOUT, timeout=20)
        if '--pure' not in help_text or (opts.attach_fixture and '--file' not in help_text):
            raise SystemExit('OpenCode '+version+' lacks required run flags')
        log = opts.out.with_suffix('.log')
        log.parent.mkdir(parents=True, exist_ok=True)
        diagnostics = Path(tempfile.mkdtemp(prefix=opts.out.stem+'.opencode-', dir=log.parent))
        print('OpenCode diagnostics', diagnostics, file=sys.stderr, flush=True)
        result = dict(version=version, model='q4m1/'+opts.alias, prompt=prompt, offline_client=True,
                      limits=cfg['provider']['q4m1']['models'][opts.alias]['limit'],
                      max_steps=cfg['agent']['build'].get('steps'), diagnostics=str(diagnostics),
                      passed=False, completed=False)
        if opts.peer:
            result.update(engine='qwen4m1', arguments=argv, thinking_budget=opts.thinking_budget,
                          sample_fields=['seconds', 'processes', 'rss_bytes', 'footprint_bytes',
                                         'read_bytes', 'sum_lifetime_peak_bytes'],
                          samples=[], headroom_mib=[], vm_pages=[], page_size=os.sysconf('SC_PAGESIZE'),
                          process_cap=opts.memory_mib*2**20, max_seconds=opts.timeout+330)
            stop = threading.Event()

            def monitor_peer():
                try:
                    measure(server, result, stop)
                except Exception as error:
                    result['guard'] = 'peer measurement failed: '+str(error)
                    server.terminate()

            monitor = threading.Thread(target=monitor_peer, daemon=True)
        started = time.monotonic()
        with log.open('w') as output:
            server = subprocess.Popen(argv, env=server_env, stdout=output, stderr=output)
        try:
            if opts.peer:
                result['server_pid'] = server.pid
                monitor.start()
                result['aliases'] = wait_for_peer(server, base, opts.peer_model, opts.ctx)
                result['startup_s'] = time.monotonic()-started
                result['before'] = peer_snapshot(base, server, opts)
            else:
                wait_for_server(server, base, log)
                initial = snapshot(log)[-1]
            result.update(client(exe, opts, cwd, env, prompt, inputs, diagnostics))
            # Save the client outcome before validating counters. An interrupted
            # request may leave a partial final block in the model log.
            if opts.peer:
                result.update(client_passed=result['passed'], client_completed=result['completed'])
                provisional = dict(result, completed=False, passed=False)
                opts.out.write_text(json.dumps(provisional)+'\n')
                result['after'] = peer_snapshot(base, server, opts)
                peer_totals(result)
            else:
                opts.out.write_text(json.dumps(result, indent=2)+'\n')
        except (Exception, KeyboardInterrupt) as error:
            if opts.peer:
                result.update(error=repr(error), completed=False, passed=False)
            raise
        finally:
            if opts.peer:
                stop.set()
                if monitor.ident is not None:
                    monitor.join()
                if server.poll() is not None:
                    result.setdefault('guard', 'peer exited before requested shutdown')
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
                if opts.peer:
                    result['guard'] = 'peer cleanup timed out'
            if opts.peer:
                result['server_returncode'] = server.returncode
                finish_peer(result, log)
                opts.out.write_text(json.dumps(result, indent=2)+'\n')
        if not opts.peer:
            stats = snapshot(log)
            final = stats[-1]
            coverage(final)
            if final['requests'] <= initial['requests']:
                result.update(completed=False, passed=False)
            result.update(task_swapins=final['task_ledger_swapins'],
                          tokens_processed=(final['engram_rows']-initial['engram_rows'])//16,
                          resources=resources(stats), peak_footprint_bytes=final['peak_footprint_bytes'],
                          peak_rss_bytes=final['peak_rss_bytes'])
            opts.out.write_text(json.dumps(result, indent=2)+'\n')
        bulky = {'samples', 'vm_pages', 'headroom_mib', 'before', 'after'}
        print(json.dumps({k:v for k,v in result.items() if k not in bulky}))
        if not result['completed']:
            reason = 'timed out' if result['timed_out'] else 'failed'
            raise SystemExit(f'OpenCode {reason}. See {opts.out} and {diagnostics}')


if __name__ == '__main__':
    check()
