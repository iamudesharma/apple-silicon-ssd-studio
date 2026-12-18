"""Small paired probes for an already running loopback switch.py chat endpoint.

Each run is sequential. No model starts, generated program execution or real
tool invocations. Captures include the complete requests and model responses.
"""
import argparse
from dataclasses import replace
import http.client
import json
import math
import os
from pathlib import Path
import secrets
import tempfile
import time
from urllib.parse import urlsplit

import bench
import coding_cases as coding
from peer_models import TARGETS


CHAT = '/v1/chat/completions'
MAX_RESPONSE = 2 * 1024**2
CLARIFICATIONS = {
    'pagination_bug': (
        'The reported 1 for pages(0, 7) is the bug. For zero entries return zero pages. '
        'Do not create a page for an empty remainder.',),
    'lru_trace': (
        'The spaces separate ten single-key accesses. Count a hit only for a key already '
        'present immediately before access. Track the ordered slots after every access '
        'internally. Output only the requested final JSON, with no code fence.',),
    'tariff_revision': (
        'Apply the tiers to units 1 through 3, units 4 through 23 and units 24 onward '
        'respectively. A quantity wholly in the free tier incurs no charge.',
        'Test eligibility against the original unit count before subtracting any tier. '
        'Apply the discount to the full charge including all tiers before applying the cap.'),
}
# Ledger remains byte-for-byte identical as the independent greedy control.
ANSWERS = {'schema': {'sku': 'MX3', 'stock': 9},
           'streamed_tool': {'filename': 'src/cache.cpp', 'line': 37}}
SCHEMA = dict(type='object', properties=dict(sku=dict(type='string'), stock=dict(type='integer')),
              required=['sku', 'stock'], additionalProperties=False)
LOOKUP = dict(type='function', function=dict(name='lookup', strict=True,
              description='Find a single line in a repository file.',
              parameters=dict(type='object', additionalProperties=False,
                              properties=dict(filename=dict(type='string'), line=dict(type='integer')),
                              required=['filename', 'line'])))


def endpoint(base):
    address = urlsplit(base)
    if (address.scheme != 'http' or address.hostname not in ('127.0.0.1', '::1', 'localhost')
            or address.path not in ('', '/', '/v1', '/v1/') or address.username is not None
            or address.query or address.fragment or address.port == 0):
        raise ValueError('Expected a loopback HTTP base URL')
    return ('::1' if address.hostname == '::1' else '127.0.0.1', address.port or 80)


def strict_json(text):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError('Repeated JSON key')
        return result

    def invalid(value):
        raise ValueError('Invalid JSON number ' + value)

    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def join_stream(raw, model):
    """Reassemble one streamed call, including fragments and the final usage chunk."""
    result = dict(model=model)
    message = dict(role=None, content='', reasoning_content='')
    call = dict(id='', type='', function=dict(name='', arguments=''))
    finish = None
    have_tool = False
    done = False
    for line in raw.split('\n'):
        if not line.startswith('data:'):
            continue
        if done:
            raise ValueError('Stream data after DONE')
        data = line[5:].strip()
        if data == '[DONE]':
            done = True
            continue
        event = strict_json(data)
        if ('error' in event or event['model'] != model or not event['id'] or
                event['id'] != result.setdefault('id', event['id'])):
            raise ValueError('Stream error or changed model/request')
        for key in ('usage', 'timings', 'metrics'):
            if event.get(key) is not None:
                result[key] = event[key]
        if event['choices'] == [] and event.get('usage') is not None:
            if finish is None:
                raise ValueError('Premature usage chunk')
            continue
        choice, = event['choices']
        if finish is not None or choice['index'] != 0:
            raise ValueError('Unexpected choice')
        finish = choice.get('finish_reason')
        delta = choice['delta']
        if 'role' in delta:
            message['role'] = delta['role']
        for key in ('content', 'reasoning_content'):
            message[key] += delta.get(key) or ''
        for part in delta.get('tool_calls') or []:
            have_tool = True
            if part['index'] != 0:
                raise ValueError('Unexpected tool index')
            for key in ('id', 'type'):
                if part.get(key):
                    if call[key]:
                        raise ValueError('Repeated tool header')
                    call[key] = part[key]
            for key in ('name', 'arguments'):
                call['function'][key] += part.get('function', {}).get(key) or ''
    if not done or not finish or not result.get('usage'):
        raise ValueError('Incomplete stream or missing requested usage')
    if have_tool:
        message['tool_calls'] = [call]
    result['choices'] = [dict(index=0, message=message, finish_reason=finish)]
    return result


def send(address, row, timeout):
    """POST to a fixed loopback address with no environment proxy or redirects."""
    payload = row['payload']
    start = time.monotonic()
    conn = http.client.HTTPConnection(*address, timeout=timeout)
    raw = bytearray()
    try:
        conn.request('POST', CHAT, json.dumps(payload).encode(), {'Content-Type': 'application/json'})
        with conn.getresponse() as reply:
            row['http_status'] = reply.status
            row['headers_ms'] = (time.monotonic()-start)*1000
            while len(raw) <= MAX_RESPONSE:
                if time.monotonic()-start >= timeout:
                    raise TimeoutError('Chat request deadline exceeded')
                chunk = reply.read1(65536)
                if not chunk:
                    break
                raw.extend(chunk)
            if len(raw) > MAX_RESPONSE:
                raise ValueError('Oversized response')
    finally:
        conn.close()
        row['wall_s'] = time.monotonic()-start
        row['raw'] = raw.decode('utf-8', errors='replace')
    if row['http_status'] != 200:
        raise ValueError(f"HTTP {row['http_status']}")
    text = raw.decode('utf-8')
    if payload.get('stream'):
        return join_stream(text, payload['model'])
    response = strict_json(text)
    del row['raw']  # The complete JSON object is retained in row['response'].
    return response


def object_check(text, expected):
    try:
        value = strict_json(text)
    except (ValueError, TypeError, RecursionError):
        return False, False
    shape = (type(value) is dict and value.keys() == expected.keys()
             and all(type(value[key]) is type(want) for key, want in expected.items()))
    return shape, shape and value == expected


def grade(response, model, expected=None, task=None, name=''):
    choice, = response['choices']
    message = choice['message']
    if response['model'] != model or message.get('role') != 'assistant' or choice['index'] != 0:
        raise ValueError('Wrong response model, role or choice index')
    text = message.get('content') or ''
    if not isinstance(text, str):
        raise ValueError('Expected text content')
    calls = message.get('tool_calls') or []
    finish = choice['finish_reason']
    score = {}
    if task is not None:
        score = coding.grade(task, text)
        correct = score['passed']
        if task.function:
            # The existing checker tolerates fences. Record output shape separately.
            shape = text.strip().startswith('def ') and (task.function != 'reserve' or
                                                         len(text.strip().splitlines()) > 1)
        else:
            reference = dict(hits=3, misses=7, evicted=list('BCAB'), oldest_first=list('DEA'))
            shape, _ = object_check(text, reference)
    elif name == 'streamed_tool':
        call = calls[0] if len(calls) == 1 else {}
        fn = call.get('function', {})
        shape, correct = object_check(fn.get('arguments'), expected)
        shape = bool(shape and call.get('type') == 'function' and isinstance(call.get('id'), str)
                     and call['id'] and fn.get('name') == 'lookup' and not text)
        correct = shape and correct
    elif name == 'schema':
        shape, correct = object_check(text, expected)
    else:
        # Exact means no trimming, code fences, extra line or explanation.
        shape = correct = text == expected
    valid_end = finish == ('tool_calls' if name == 'streamed_tool' else 'stop')
    valid_end &= name == 'streamed_tool' or not calls
    status = score.get('status', 'pass' if correct else 'incorrect')
    if not valid_end:
        status = 'truncated' if finish == 'length' else 'invalid_finish'
    return dict(score, passed=correct and valid_end, status=status,
                format_passed=shape and valid_end, finish_reason=finish)


def measure(row):
    response = row['response']
    usage = response.get('usage', {})
    row['reasoning_tokens'] = usage.get('completion_tokens_details', {}).get('reasoning_tokens')
    msg = response['choices'][0]['message']
    row['separate_reasoning'] = bool(msg.get('reasoning_content'))
    row['visible'] = bool((msg.get('content') or '').strip())
    try:
        row.update(coding._measure(response, True))
        known = ('cache_n' in response['timings'] or
                 'cached_tokens' in usage.get('prompt_tokens_details', {}))
        dedup = response.get('metrics', {}).get('cache', {}).get('deduplicated_tokens')
        row['cache_clean'] = (not (row['cached_tokens'] or dedup)
                              if known and dedup is not None else None)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        row['timing_error'] = str(error)


def parity(left, right, fresh_pair):
    if not all(r.get('finish_reason') == 'stop' for r in (left, right)):
        return dict(comparable=False, reason='missing complete replies')
    a, b = left['payload'], right['payload']
    identical = a['cache_salt'] != b['cache_salt'] and (
        {**a, 'cache_salt': None} == {**b, 'cache_salt': None})
    original = left['response']['choices'][0]['message']
    replay = right['response']['choices'][0]['message']
    cache = left.get('cache_clean')
    return dict(comparable=bool(identical and right.get('cache_clean') and
                                (cache is True if fresh_pair else left.get('cached_tokens', 0) > 0)),
                identical_except_salt=identical, original_cached_tokens=left.get('cached_tokens'),
                replay_cached_tokens=right.get('cached_tokens'),
                same_visible_text=original.get('content') == replay.get('content'),
                same_reasoning=original.get('reasoning_content') == replay.get('reasoning_content'),
                both_correct=left['passed'] and right['passed'])


def user(text):
    return dict(role='user', content=text)


def history(row):
    if not row.get('visible'):
        return None
    msg = row['response']['choices'][0]['message']
    return row['payload']['messages'] + [dict(role='assistant', content=msg['content'])]


def coding_suite(ask, result):
    controls = []
    for variant in ('original', 'clarified'):
        summary = result['coding'][variant] = dict(cases={}, correct=0, total=len(coding.CASES))
        for case, tasks in coding.CASES.items():
            past, turns = [], []
            for i, task in enumerate(tasks):
                if variant == 'clarified' and case in CLARIFICATIONS:
                    task = replace(task, prompt=task.prompt + '\n' + CLARIFICATIONS[case][i])
                label = variant + '.' + case
                messages = past + [user(task.prompt)] if past is not None else None
                row = ask(f'{label}.{i+1}', messages, task.limit, task=task, salt=label)
                turns.append(row)
                past = history(row)
            if case == 'ledger':
                controls.append(row)
            summary['cases'][case] = dict(passed=all(t['passed'] for t in turns),
                                          turns=[t['status'] for t in turns],
                                          format_passed=all(t['format_passed'] for t in turns))
            summary['correct'] += int(summary['cases'][case]['passed'])
    result['fresh_ledger_parity'] = parity(*controls, fresh_pair=True)


def protocol_suite(ask, result):
    system = dict(role='system', content='Always answer with exactly AMBER, with no explanation.')
    ask('system', [system, user('Reply BLUE and explain your choice.')], 24, 'AMBER')
    arithmetic = [user('A crate holds 7 rows of 6 mugs. Three mugs break. How many are intact? '
                       'Output only the integer, no explanation or punctuation.')]
    ask('answer_only', arithmetic, 24, '39', reasoning_effort='none', thinking_token_budget=0)
    ask('bounded_reasoning', arithmetic, 64, '39', reasoning_effort='low', thinking_token_budget=32)
    echo = [user('Copy this exact string and nothing else, without quotes or whitespace:\nRED|HALT|BLUE')]
    full = ask('stop_control', echo, 32, 'RED|HALT|BLUE')
    cut = ask('stop', echo, 32, 'RED', stop=['|HALT|'])
    result['stop_pair_passed'] = full['passed'] and cut['passed']
    ask('schema', [user('Return JSON with sku MX3 and stock equal to 12 minus 3. No explanation.')],
        48, ANSWERS['schema'], response_format=dict(type='json_schema', json_schema=dict(
            name='inventory', strict=True, schema=SCHEMA)))
    ask('streamed_tool', [user('Call lookup exactly once for line 37 of src/cache.cpp. No text.')],
        80, ANSWERS['streamed_tool'], stream=True, stream_options=dict(include_usage=True),
        tools=[LOOKUP], tool_choice='required', parallel_tool_calls=False)
    # Use a common prefix long enough to allow reuse. Check actual counts below.
    listing = '\n'.join(f'unit-{i:02} region=EAST port={8000+i}' for i in range(36))
    root = ask('branch_root', [user('Read this configuration.\n' + listing +
               '\nFor unit-17 only, return REGION/PORT, without other text.')],
               32, 'EAST/8017', salt='branch')
    shared = history(root)
    for name, change, expected in [('a', 'WEST', 'WEST/8017'), ('b', 'NORTH', 'NORTH/8017')]:
        edit = user(f'Update unit-17 now. Replace its old region with {change}, keep its port. '
                    'Reply only with the updated REGION/PORT.')
        messages = shared + [edit] if shared is not None else None
        sibling = ask('branch_' + name, messages, 32, expected, salt='branch')
    replay = ask('branch_b_fresh', messages, 32, expected)
    result['branch_parity'] = parity(sibling, replay, fresh_pair=False)


def run(base, model_id, save, timeout=180, suite='all'):
    address = endpoint(base)
    nonce = secrets.token_hex(8)
    result = dict(model_id=model_id, completed=False, suite=suite, rows=[], coding={})
    if suite not in ('protocol', 'coding', 'all') or not 0 < timeout <= 600:
        raise ValueError('Invalid suite or timeout')

    def ask(name, messages, limit, expected=None, *, task=None, salt=None, **options):
        row = dict(name=name, expected=expected, passed=False, format_passed=False, status='skipped')
        result['rows'].append(row)
        if messages is None:
            row['error'] = 'Missing visible parent response'
            save(result)
            return row
        payload = bench.answer_budget(dict(model=model_id, temperature=0, seed=42,
                 max_tokens=limit, cache_salt=f'fid-{nonce}-{salt or name}', messages=messages))
        payload.update(options)
        row['payload'] = payload
        try:
            response = row['response'] = send(address, row, timeout)
            row.update(grade(response, model_id, expected, task, name))
            measure(row)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError,
                OSError, http.client.HTTPException) as error:
            row.update(status='error', passed=False, format_passed=False, error=repr(error))
            if isinstance(error, (OSError, http.client.HTTPException)) or row.get('http_status', 0) >= 500:
                result['aborted'] = repr(error)
                raise
        finally:
            save(result)
        return row

    try:
        if suite != 'coding':
            protocol_suite(ask, result)
            rows = result['rows']
            result['protocol'] = dict(passed=sum(r['passed'] for r in rows), total=len(rows))
        if suite != 'protocol':
            coding_suite(ask, result)
        result['completed'] = True
    except (OSError, http.client.HTTPException, ValueError):
        if 'aborted' not in result:
            raise
    rows = result['rows']
    result.update(requests=sum('payload' in r for r in rows),
                  errors=sum(r['status'] == 'error' for r in rows),
                  skipped=sum(r['status'] == 'skipped' for r in rows),
                  measured_completion_tokens=sum(r.get('completion_tokens', 0) for r in rows),
                  wall_s=sum(r.get('wall_s', 0) for r in rows))
    save(result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:8080')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--model', choices=('both', *TARGETS), default='both')
    parser.add_argument('--suite', choices=('all', 'protocol', 'coding'), default='all')
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args(argv)
    endpoint(args.base)
    if not math.isfinite(args.timeout) or not 0 < args.timeout <= 600:
        parser.error('Use a timeout in (0, 600] seconds')
    models = list(TARGETS) if args.model == 'both' else [args.model]
    report = dict(base=args.base, timeout_s=args.timeout, suite=args.suite, models={}, completed=False)
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x') as stream:
        json.dump(report, stream)

    def save(result):
        report['models'][result['model_id']] = result
        with tempfile.NamedTemporaryFile('w', dir=out.parent, delete=False) as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(stream.name, out)

    for key in models:
        result = run(args.base, TARGETS[key].alias, save, args.timeout, args.suite)
        print(json.dumps({k: v for k, v in result.items() if k != 'rows'}), flush=True)
        if not result['completed']:
            return 1
    report['completed'] = True
    save(result)
    return int(any(r['errors'] or r['skipped'] for r in report['models'].values()))


if __name__ == '__main__':
    raise SystemExit(main())
