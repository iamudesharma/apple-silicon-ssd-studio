"""Matched loopback coding probes. Model responses are data, never Python programs."""
import argparse
import ast
import copy
from dataclasses import dataclass
import hashlib
import json
import math
import operator
from pathlib import Path
import secrets
import time
from urllib.parse import urlsplit

import bench


@dataclass(frozen=True)
class Task:
    prompt: str
    limit: int
    function: str = ''
    tests: tuple = ()


PYTHON = (' Return only the complete Python function, no Markdown, imports, annotations, '
          'tests or explanation. Use integer arithmetic, assignments, if, for and return. '
          'Allowed builtins are min, max, abs, len, sum, range and int.')
UNITS = (0, 1, 3, 4, 22, 23, 24, 39, 49, 50, 51, 52, 63, 64, 82, 100, 101, 12345)


def _cost(n):
    return 4*min(max(n-3, 0), 20) + 2*max(n-23, 0)


CASES = {
    'pagination_bug': (Task(
        'Fix this repository bug in api/pages.py. A full last page creates a phantom next '
        'page and tests/test_pages.py reports pages(0, 7) == 1. Return the fewest pages '
        'for any nonnegative integer total and positive integer size, including counts '
        'larger than 2**53. Keep the function name and positional calling convention.\n'
        'def pages(total, size):\n    return total // size + 1\n' + PYTHON, 160, 'pages',
        tuple(((n, s), (n+s-1)//s) for n, s in (
            (0, 7), (0, 1), (1, 7), (7, 7), (8, 7), (6, 3), (101, 1),
            (199, 10), (2**53+1, 2), (10**18, 10**9), (2**60+7, 11)))),),
    'ledger': (Task(
        'Write a multiline function def reserve(deltas) for an ordered list of integer '
        'account changes. Return the smallest nonnegative opening balance ensuring the '
        'balance never goes negative after any change. An empty list requires zero. '
        'For example [2, -5, 1] needs 3. Use one pass with integer accumulators.' + PYTHON,
        208, 'reserve', tuple(((xs,), -min(sum(xs[:i]) for i in range(len(xs)+1)))
                              for xs in ([], [0], [5], [-9], [3, -3], [2, -5, 1], [-7, 10, -5],
                                         [8, -2, -8, 10, -15], [-1, -2, -3], [0, 4, -12, 12, -9]))),),
    'lru_trace': (Task(
        'Trace a three-slot least-recently-used cache starting empty. Each access moves '
        'the key to newest. On a miss with all slots occupied, evict the oldest first. '
        'Accesses in order: A B C A D B D E A A. Return only a JSON object with integer '
        'counts "hits" and "misses" and arrays of uppercase strings "evicted" in chronological '
        'order and "oldest_first" for the final cache.', 144),),
    'tariff_revision': (
        Task('Implement def cost(n) for a nonnegative integer number of units. The first 3 '
             'units are free. Each of the next 20 costs 4 cents. Each remaining unit costs '
             '2 cents. Return total cents.' + PYTHON, 176, 'cost',
             tuple(((n,), _cost(n)) for n in UNITS)),
        Task('Revise the same function, preserving the previous tiers. Now if n >= 50, '
             'charge only 75 percent of the previous total, rounding the final charge '
             'down to whole cents. Then cap the total at 120 cents for every customer.'
             + PYTHON, 224, 'cost',
             tuple(((n,), min(120, _cost(n)*3//4 if n >= 50 else _cost(n))) for n in UNITS))),
}


class Unsupported(Exception):
    """The restricted checker cannot establish correctness for this construct."""


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
       ast.Gt: operator.gt, ast.GtE: operator.ge}
BUILTINS = {'abs': abs, 'len': len, 'max': max, 'min': min, 'sum': sum, 'int': int, 'range': range}
ALLOWED = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Name, ast.Load, ast.Store,
           ast.Constant, ast.Return, ast.Raise, ast.If, ast.IfExp, ast.For, ast.Assign, ast.AugAssign,
           ast.BinOp, ast.Div, ast.Compare, ast.UnaryOp, ast.USub, ast.UAdd, ast.Not, ast.BoolOp,
           ast.And, ast.Or, ast.Call, ast.Subscript, ast.List, ast.Tuple, *OPS, *CMP)


def _number(value):
    if type(value) not in (int, bool) or value.bit_length() > 96:
        raise Unsupported('expected bounded integer')
    return value


def _parse(source, task):
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise Unsupported('expected a single function')
    fn = tree.body[0]
    args = fn.args
    if (fn.decorator_list or fn.returns or getattr(fn, 'type_params', ()) or args.defaults
            or args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs
            or any(a.annotation or a.arg in BUILTINS for a in args.args)):
        raise Unsupported('unsupported signature')
    names = [a.arg for a in args.args]
    if fn.name != task.function or len(names) != len(task.tests[0][0]) or len(set(names)) != len(names):
        raise ValueError('incorrect function name or arity')
    # Check unreachable paths too. Only a literal ValueError guard can use
    # raise. Never install the exception constructor as an allowed builtin.
    inert = set()
    for i, node in enumerate(ast.walk(tree)):
        if i >= 192 or type(node) not in ALLOWED or (isinstance(node, ast.FunctionDef) and node is not fn):
            raise Unsupported('outside checker subset: '+type(node).__name__)
        if isinstance(node, ast.Raise):
            call = node.exc
            if (node.cause is not None or not isinstance(call, ast.Call)
                    or not isinstance(call.func, ast.Name) or call.func.id != 'ValueError'
                    or call.keywords or len(call.args) != 1 or not isinstance(call.args[0], ast.Constant)
                    or type(call.args[0].value) is not str):
                raise Unsupported('only raise ValueError with a literal string is recognized')
            inert.update((call, call.args[0]))
        if node in inert:
            continue
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name)
                                           or node.func.id not in BUILTINS or node.keywords):
            raise Unsupported('unrecognized call')
        if (isinstance(node,ast.Call) and node.func.id=='int' and len(node.args)==1
                and isinstance(node.args[0],ast.BinOp) and isinstance(node.args[0].op,ast.Div)):
            # ast uses singleton operator nodes. Validate by expression, not
            # by operator identity. No general-purpose float evaluation.
            inert.add(node.args[0])
        if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Div) and node not in inert:
            raise Unsupported('division outside int')
        if isinstance(node, ast.Constant):
            _number(node.value)
    return names, fn.body


class _Return(Exception):
    pass


class _Checker:
    """Flat sequences, 96-bit operands and a fixed or input-linear operation budget."""
    def __init__(self, names, args, units=0):
        self.values = dict(zip(names, args))
        # Permit O(n) solutions for the bounded tariff fixture. Only inputs
        # supplied by the tests can raise the budget, never generated code.
        units=max(0,min(units,max(UNITS)))
        self.range_limit=max(64,units)
        self.left = 2048+20*units

    def tick(self):
        self.left -= 1
        if self.left < 0:
            raise Unsupported('operation limit')

    def binary(self, op, a, b):
        return _number(OPS[type(op)](_number(a), _number(b)))

    def expr(self, n):
        self.tick()
        if isinstance(n, ast.Name):
            return self.values[n.id]
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, (ast.List, ast.Tuple)):
            return tuple(_number(self.expr(item)) for item in n.elts)
        if isinstance(n, ast.Subscript):
            return self.expr(n.value)[_number(self.expr(n.slice))]
        if isinstance(n, ast.BinOp):
            return self.binary(n.op, self.expr(n.left), self.expr(n.right))
        if isinstance(n, ast.UnaryOp):
            v = self.expr(n.operand)
            # Logical negation uses the same bounded values as an if test,
            # including empty sequences. Arithmetic signs still require integers.
            if isinstance(n.op, ast.Not):
                return not v
            return {ast.USub: operator.neg, ast.UAdd: operator.pos}[type(n.op)](_number(v))
        if isinstance(n, ast.Compare):
            left = _number(self.expr(n.left))
            for op, rhs in zip(n.ops, n.comparators):
                right = _number(self.expr(rhs))
                if not CMP[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(n, ast.BoolOp):
            for e in n.values:
                value = self.expr(e)
                if bool(value) == isinstance(n.op, ast.Or):
                    return value
            return value
        if isinstance(n, ast.IfExp):
            return self.expr(n.body if self.expr(n.test) else n.orelse)
        if isinstance(n, ast.Call):
            if (n.func.id=='int' and len(n.args)==1 and isinstance(n.args[0],ast.BinOp)
                    and isinstance(n.args[0].op,ast.Div)):
                div=n.args[0]
                return _number(int(_number(self.expr(div.left)) / _number(self.expr(div.right))))
            values = [self.expr(a) for a in n.args]
            name = n.func.id
            if name == 'range':
                if any(abs(_number(v)) > self.range_limit+1 for v in values):
                    raise Unsupported('range limit')
                items=range(*values)
                if len(items)>self.range_limit:
                    raise Unsupported('range limit')
                return items
            if name in ('sum','min','max') and len(values)==1 and isinstance(values[0],range):
                self.left-=len(values[0])
                self.tick()
            return _number(BUILTINS[name](*values))
        raise Unsupported(type(n).__name__)

    def bind(self, target, value):
        if isinstance(target, ast.Name) and target.id not in BUILTINS:
            self.values[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)) and len(target.elts) == len(value):
            for name, scalar in zip(target.elts, value):
                self.bind(name, _number(scalar))
        else:
            raise Unsupported('assignment target')

    def block(self, statements):
        for n in statements:
            self.tick()
            if isinstance(n, ast.Raise):
                # The checker owns this failure. Never visit the model's call.
                raise ValueError('guard reached on a required input')
            if isinstance(n, ast.Return):
                raise _Return(self.expr(n.value) if n.value else None)
            if isinstance(n, ast.Assign):
                value = self.expr(n.value)
                for t in n.targets:
                    self.bind(t, value)
            elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
                self.bind(n.target, self.binary(n.op, self.expr(n.target), self.expr(n.value)))
            elif isinstance(n, ast.If):
                self.block(n.body if self.expr(n.test) else n.orelse)
            elif isinstance(n, ast.For):
                for item in self.expr(n.iter):
                    self.tick()
                    self.bind(n.target, item)
                    self.block(n.body)
                self.block(n.orelse)
            else:
                raise Unsupported(type(n).__name__)


def _grade(task, text):
    if len(text) > 3072:
        raise Unsupported('source length limit')
    text = text.strip()
    lines = text.splitlines()
    if len(lines) > 2 and lines[0].lower() in ('```', '```python', '```py', '```json') and lines[-1] == '```':
        text = '\n'.join(lines[1:-1])
    if not task.function:
        expected = dict(hits=3, misses=7, evicted=list('BCAB'), oldest_first=list('DEA'))
        value = json.loads(text)
        passed = json.dumps(value, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True)
        return [dict(expected=expected, actual=value, passed=passed)]
    names, body = _parse(text, task)
    checks = []
    for args, expected in task.tests:
        value = None
        try:
            _Checker(names, args, args[0] if task.function=='cost' else 0).block(body)
        except _Return as result:
            value = result.args[0]
        checks.append(dict(args=args, expected=expected,
                           actual=value if type(value) in (int, bool) else None,
                           passed=type(value) is int and value == expected))
    return checks


def grade(task, text):
    try:
        checks = _grade(task, text)
    except (Unsupported, RecursionError) as exc:
        return dict(status='unsupported', passed=False, reason=str(exc))
    except (SyntaxError, ValueError, TypeError, KeyError, IndexError, ArithmeticError) as exc:
        return dict(status='incorrect', passed=False, reason=str(exc))
    passed = all(c['passed'] for c in checks)
    return dict(status='pass' if passed else 'incorrect', passed=passed, checks=checks)


def _score_response(task, response):
    choice = response['choices'][0]
    score = grade(task, choice['message'].get('content') or '')
    if choice.get('finish_reason') == 'length':
        score.update(status='truncated', passed=False)
    return score


def rescore(coding):
    """Recheck captured prompts and raw responses without using the original verdict."""
    cases, seen = [], set()
    for original in coding['cases']:
        name = original['name']
        if name in seen or name not in CASES or len(original['turns']) != len(CASES[name]):
            raise ValueError(f'unknown, duplicate or incomplete coding case {name}')
        seen.add(name)
        turns = []
        for task, recorded in zip(CASES[name], original['turns']):
            if recorded['payload']['messages'][-1] != dict(role='user', content=task.prompt):
                raise ValueError(f'prompt changed for {name}')
            score = _score_response(task, recorded['response'])
            turns.append(dict(original_status=recorded.get('status'), **score))
        status = next((t['status'] for t in turns if not t['passed']), 'pass')
        cases.append(dict(name=name, status=status, passed=status=='pass', turns=turns))
    return dict(model_id=coding.get('model_id'), original_correct=coding.get('correct'),
                correct=sum(c['passed'] for c in cases), captured=len(cases), total=len(CASES),
                unsupported=sum(any(t['status']=='unsupported' for t in c['turns']) for c in cases),
                cases=cases)


def _measure(response, followup):
    usage, timing = response['usage'], response['timings']
    metrics = response.get('metrics', {})
    prompt = usage['prompt_tokens']
    cached = timing.get('cache_n', usage.get('prompt_tokens_details', {}).get('cached_tokens', 0))
    dedup = metrics.get('cache', {}).get('deduplicated_tokens', 0)
    if not followup and (cached or dedup):
        raise ValueError('unexpected prompt reuse across independent coding cases')
    prefill = metrics.get('prefill', {}).get('tokens', prompt-cached-dedup)
    generated = timing['predicted_n']
    steps = metrics.get('decode', {}).get('tokens', generated-1)
    prefill_ms, decode_ms = timing['prompt_ms'], timing['predicted_ms']
    latency = metrics.get('request_latency', {}).get('ttft_ms')
    if not (0 <= cached <= prompt and 0 <= prefill <= prompt
            and generated == usage.get('completion_tokens',generated)
            and bench.valid_decode_count(timing,metrics,steps)
            and all(math.isfinite(x) and x >= 0 for x in (prefill_ms, decode_ms))):
        raise ValueError('invalid coding benchmark token counts or timings')
    return dict(prompt_tokens=prompt, cached_tokens=cached, deduplicated_tokens=dedup,
                prefill_tokens=prefill, prefill_ms=prefill_ms, completion_tokens=generated,
                prompt_tps=prefill*1000/prefill_ms if prefill_ms else None,
                ttft_ms=latency if latency is not None else prefill_ms,
                ttft_source='server' if latency is not None else 'prompt_ms_proxy',
                decode_steps=steps, first_batch_tokens=generated-steps, decode_ms=decode_ms,
                generation_tps=steps*1000/decode_ms if decode_ms and steps else None)


def _summary(cases):
    turns = [turn for case in cases for turn in case['turns']]
    totals = {key: sum(turn[key] for turn in turns)
              for key in ('prompt_tokens', 'cached_tokens', 'prefill_tokens', 'completion_tokens',
                          'decode_steps', 'prefill_ms', 'decode_ms', 'wall_s')}
    p, d = totals['prefill_ms'], totals['decode_ms']
    return dict(totals, requests=len(turns), passed_turns=sum(t['passed'] for t in turns),
                prompt_tps=totals['prefill_tokens']*1000/p if p else None,
                generation_tps=totals['decode_steps']*1000/d if d else None,
                mean_ttft_ms=sum(t['ttft_ms'] for t in turns)/len(turns))


def run(base, model_id, save):
    """Run five requests against a running loopback server and save after each case."""
    endpoint = urlsplit(base)
    if (endpoint.scheme != 'http' or endpoint.hostname not in ('127.0.0.1', 'localhost', '::1')
            or endpoint.path.rstrip('/') not in ('', '/v1') or endpoint.query or endpoint.fragment
            or endpoint.username is not None):
        raise ValueError('expected a loopback HTTP base URL')
    url = base.rstrip('/') + ('/chat/completions' if endpoint.path.rstrip('/') else '/v1/chat/completions')
    cases = []
    result = dict(model_id=model_id, cases=cases, completed=False, total=len(CASES))
    nonce = secrets.token_hex(8)
    for name, tasks in CASES.items():
        turns, history = [], []
        for task in tasks:
            messages = history + [dict(role='user', content=task.prompt)]
            payload = dict(model=model_id, messages=messages, temperature=0, seed=42,
                           max_tokens=task.limit, cache_salt=f'coding-{nonce}-{name}')
            start = time.monotonic()
            response = bench.call(url, bench.answer_budget(payload), timeout=180)
            wall = time.monotonic()-start
            choice = response['choices'][0]
            text = choice['message'].get('content') or ''
            score = _score_response(task, response)
            turns.append(dict(payload=payload, response=response, wall_s=wall,
                              **_measure(response, bool(history)), **score))
            history = messages + [dict(role='assistant', content=text)]
        status = next((t['status'] for t in turns if not t['passed']), 'pass')
        cases.append(dict(name=name, turns=turns, passed=status=='pass', status=status))
        result.update(completed=len(cases)==len(CASES), correct=sum(c['passed'] for c in cases),
                      unsupported=sum(any(t['status']=='unsupported' for t in c['turns']) for c in cases),
                      summary=_summary(cases))
        save(copy.deepcopy(result))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rescore', nargs='+', type=Path, required=True,
                        help='dual_bench captures containing saved coding responses')
    parser.add_argument('--out', type=Path, help='new JSON file, default stdout')
    args = parser.parse_args(argv)
    results = []
    for path in args.rescore:
        raw = path.read_bytes()
        capture = json.loads(raw)
        coding = capture.get('coding', capture)
        if not coding.get('cases'):
            parser.error(f'no coding cases in {path}')
        results.append(dict(source=str(path), source_sha256=hashlib.sha256(raw).hexdigest(),
                            **rescore(coding)))
    data = dict(checker='coding-v4', captures=results)
    output = json.dumps(data, indent=2, allow_nan=False)+'\n'
    if args.out:
        with args.out.open('x') as f:
            f.write(output)
    else:
        print(output, end='')


if __name__ == '__main__':
    main()
