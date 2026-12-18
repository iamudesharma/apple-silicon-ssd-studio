"""Fixed local release prompts and bounded functional checks. No shell or generated file access."""
import argparse
import ast
from contextlib import closing
from copy import deepcopy
import hashlib
import http.client
import json
import operator
import os
from pathlib import Path
import re
import secrets
import sqlite3
import tempfile

import bench
import coding_cases as coding
import fidelity
from peer_models import TARGETS


VERSION = 'release-coding-v1'
PYTHON = {
    'streak': coding.Task(
        'Implement def streak(xs) for a list of integers. Return the length of the longest '
        'contiguous strictly increasing run. An empty list has length zero. Equal adjacent '
        'elements break the run.' + coding.PYTHON, 208, 'streak',
        tuple(((xs,), answer) for xs, answer in (
            ([], 0), ([1], 1), ([3, 2, 1], 1), ([1, 1, 1], 1), ([-9, -3, -1, 1], 4),
            ([1, 2, 2, 3, 4], 3), ([4, 7, 8, -2, 1], 3), ([2, 8, 3, 9, 5, 6], 2)))),
    'overlap_debug': coding.Task(
        'Debug this Python scheduling function. Half-open integer intervals [a,b) and '
        '[c,d) always have a<=b and c<=d. Return the length of their intersection. '
        'It sometimes bills an extra hour or even negative hours.\n'
        'def overlap(a,b,c,d):\n    return min(b,d) - max(a,c) + 1\n' + coding.PYTHON,
        112, 'overlap', tuple((args, max(0, min(args[1], args[3])-max(args[0], args[2])))
                              for args in [(0, 3, 3, 8), (4, 8, 0, 2), (0, 0, 0, 0),
                                           (-4, 5, -2, 1), (-7, -1, -8, -2), (1, 4, 1, 4), (3, 9, 5, 11)])),
}
TS_INPUTS = ((20, 7, 2), (20, 23, 0), (10, 4, 50), (0, 10, 10),
             (10, 10, 3), (90, 111, 22), (1, 0, 0), (8, 1, 0))
CART = ((12, 3, 25), (99, 1, 10), (0, 4, 100), (3, 0, 50), (101, 9, 0), (49, 10, 100))
FILES = {
    'pricing.py': coding.Task('', 0, 'line', tuple(((p, n), p*n) for p, n, _ in CART)),
    'discounts.py': coding.Task('', 0, 'apply', tuple(((p*n, pct), p*n*(100-pct)//100) for p, n, pct in CART)),
}
LOOKUP = dict(filename='ci/build.log', line=2)
LOG = ('Starting tests', 'FAIL scheduler.py:17 expected=0 actual=1', 'Run complete')


def schema(**fields):
    spec = dict(type='object', properties={k: dict(type=v) for k, v in fields.items()},
                required=list(fields), additionalProperties=False)
    return dict(response_format=dict(type='json_schema', json_schema=dict(name='result', strict=True, schema=spec)))


# Independent initial requests. Keep this set frozen across builds, even after failures.
CASES = {
    **{name:(task.prompt, task.limit, {}) for name, task in PYTHON.items()},
    'typescript': (
        'Our quota service accepts nonnegative integer counts. Compute limit minus used plus '
        'refund, clamped to [0, limit]. Return only one TypeScript function with this signature: '
        'export function remaining(limit: number, used: number, refund: number): number '
        'Use a single return expression with only these three names, decimal integers, '
        'parentheses, +, -, *, Math.min and Math.max. No comments or Markdown.', 112, {}),
    'sql_totals': (
        'SQLite tables accounts(id INTEGER PRIMARY KEY) and payments(account_id INTEGER, '
        'status TEXT, cents INTEGER). List every account ID and its total cents of paid '
        "payments (status = 'paid'), including zero for accounts without paid payments. "
        'Sort by ID ascending. Return only one SELECT query with these two columns.', 160, {}),
    'sql_debug': (
        'SQLite table runs(id INTEGER PRIMARY KEY, job TEXT, status TEXT). This query '
        "counts failures too: SELECT job, MAX(id) FROM runs GROUP BY job. Fix it to return "
        "each job and the highest id among its rows with status = 'ok'. Exclude jobs "
        'without a success. Sort by job ascending. Return only one SELECT query.', 128, {}),
    'two_file_fix': (
        'Fix both Python files. pricing.py contains def line(price, qty): return price + qty. '
        'discounts.py contains def apply(total, pct): return total - pct. Checkout calls '
        'apply(line(price, qty), pct). Inputs are nonnegative integers. Multiply unit price '
        'in cents by quantity, then discount the total by pct percent (0 through 100) and '
        'floor the final price in cents. Return one JSON object mapping the two original '
        'filenames to their replacement source strings. Each file must contain just the '
        'original function signature and a return expression. Use integer arithmetic only.',
        192, schema(**{name:'string' for name in FILES})),
    'trace': (
        'Trace this Python code. Reply with exactly the single line printed, no quotes, '
        'Markdown or explanation.\nxs = [3, 1, 4]\nys = xs[:]\nxs[0] = 9\nys.append(xs[-1])\n'
        "print(sum(xs), len(ys), ys[0], sep='|')", 32, {}),
    'structured': (
        'Parse these build events in order: PASS core, FAIL lint, FAIL core, PASS lint, '
        'FAIL api. Return JSON with failed equal to the number of FAIL events (integer) '
        'and last equal to the name of the last failing job (string).', 48,
        schema(failed='integer', last='string')),
    'tool_debug': (
        'Call lookup exactly once for line 2 of ci/build.log. Emit no text during the call. '
        'After receiving the tool result, reply only with the failing filename and line '
        'number in filename:line format.', 80,
        dict(stream=True, stream_options=dict(include_usage=True), tools=[fidelity.LOOKUP],
             tool_choice='required', parallel_tool_calls=False)),
}
SETTINGS = dict(temperature=0, seed=42)
FOLLOWUP_LIMIT = 32
PROMPT_SHA = hashlib.sha256(json.dumps([VERSION, SETTINGS, CASES, LOG, FOLLOWUP_LIMIT],
                                      sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def typescript(source):
    """Interpret only a typed numeric return expression within the JS safe integer range."""
    if len(source)>1024:
        raise coding.Unsupported('TypeScript source too long')
    match = re.fullmatch(
        r'export\s+function\s+remaining\s*\(\s*limit\s*:\s*number\s*,\s*used\s*:\s*number'
        r'\s*,\s*refund\s*:\s*number\s*\)\s*:\s*number\s*\{\s*return\b[ \t]*'
        r'([A-Za-z0-9+*(.\-][A-Za-z0-9+*(),.\- \t\n\r]*)(?:;\s*)?\}', source.strip(), re.ASCII)
    if not match or re.search(r'\+\+|--|\*\*|\b0[0-9xXoObB]', source):
        raise coding.Unsupported('expected the specified TypeScript function and return expression')
    raw = match[1].rstrip()
    # Parse the arithmetic intersection only. Never compile or eval the response.
    root = ast.parse(raw, mode='eval').body
    if len(list(ast.walk(root)))>96:
        raise coding.Unsupported('TypeScript expression size')
    operators = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul}

    def value(node, env):
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.Constant) and type(node.value) is int:
            out = node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            out = -value(node.operand, env)
        elif isinstance(node, ast.BinOp) and type(node.op) in operators:
            out = operators[type(node.op)](value(node.left, env), value(node.right, env))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and isinstance(node.func.value, ast.Name) and node.func.value.id=='Math'
              and node.func.attr in ('min','max') and node.args and not node.keywords):
            fn = min if node.func.attr=='min' else max
            out = fn(value(arg,env) for arg in node.args)
        else:
            raise coding.Unsupported('outside TypeScript numeric subset')
        if abs(out)>2**53-1:
            raise coding.Unsupported('unsafe JS integer')
        return out

    checks=[]
    for args in TS_INPUTS:
        limit, used, refund = args
        expected=max(0,min(limit,limit-used+refund))
        actual=value(root, dict(limit=limit,used=used,refund=refund))
        checks.append(dict(args=args, expected=expected, actual=actual, passed=actual==expected))
    return checks


def sqlite_query(text, name, variant):
    """Single untrusted read on disposable data, denied by default with bounded VM work."""
    if not re.match(r'^\s*SELECT\b', text, re.I) or len(text.encode())>2048:
        raise coding.Unsupported('one SELECT required')
    with closing(sqlite3.connect(':memory:', cached_statements=0)) as db:
        db.execute('PRAGMA temp_store=MEMORY')
        db.execute('PRAGMA trusted_schema=OFF')
        if name=='sql_totals':
            tables={'accounts','payments'}
            db.execute('CREATE TABLE accounts(id INTEGER PRIMARY KEY)')
            db.execute('CREATE TABLE payments(account_id INTEGER, status TEXT, cents INTEGER)')
            db.executemany('INSERT INTO accounts VALUES(?)', [(7,), (11,), (2,), (5,)])
            rows=[(2,'paid',10), (2,'paid',10), (7,'paid',45), (2,'void',90), (5,'void',80)]
            if variant:
                rows=[(11,'paid',4), (7,'void',17), (11,'paid',28)]
            db.executemany('INSERT INTO payments VALUES(?,?,?)', rows)
            expected=[(2,0),(5,0),(7,0),(11,32)] if variant else [(2,20),(5,0),(7,45),(11,0)]
        else:
            tables={'runs'}
            db.execute('CREATE TABLE runs(id INTEGER PRIMARY KEY, job TEXT, status TEXT)')
            rows=[(8,'b','ok'), (1,'a','ok'), (4,'a','ok'), (9,'b','fail'), (3,'z','fail')]
            if variant:
                rows=[(21,'b','fail'), (33,'z','ok'), (15,'z','ok'), (17,'a','ok')]
            db.executemany('INSERT INTO runs VALUES(?,?,?)', rows)
            expected=[('a',17),('z',33)] if variant else [('a',4),('b',8)]
        db.execute('PRAGMA query_only=ON')
        for limit, cap in (('LENGTH',8192), ('SQL_LENGTH',2048), ('EXPR_DEPTH',32),
                           ('VDBE_OP',2048), ('COLUMN',16), ('COMPOUND_SELECT',1),
                           ('ATTACHED',0), ('VARIABLE_NUMBER',0), ('WORKER_THREADS',0)):
            db.setlimit(getattr(sqlite3,'SQLITE_LIMIT_'+limit), cap)

        def allowed(action, item, detail, database, source):
            if (action==sqlite3.SQLITE_SELECT or
                action==sqlite3.SQLITE_READ and item in tables and database in ('main',None) or
                action==sqlite3.SQLITE_FUNCTION and detail in ('sum','count','max','min','coalesce','ifnull')):
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        db.set_authorizer(allowed)
        db.set_progress_handler(lambda: 1, 20000)
        actual=db.execute(text).fetchmany(len(expected)+1)
        # Reject BLOBs, non-finite numbers, NULLs and coerced types before
        # attempting to retain the candidate rows in a JSON capture.
        if any(len(row)!=2 or type(row[0]) is not type(expected[0][0]) or type(row[1]) is not int
               for row in actual):
            raise ValueError('expected two correctly typed columns')
        return dict(expected=expected,actual=actual,passed=actual==expected)


def score(name, model, response):
    if name in ('tool_debug','structured','trace','tool_answer'):
        expected = {'tool_debug':LOOKUP, 'structured':dict(failed=3,last='api'),
                    'trace':'14|4|3','tool_answer':'scheduler.py:17'}[name]
        kind={'tool_debug':'streamed_tool','structured':'schema'}.get(name,name)
        return fidelity.grade(response, model, expected=expected, name=kind)
    choice, = response['choices']
    msg=choice['message']
    if response['model']!=model or msg.get('role')!='assistant' or choice['index']!=0:
        raise ValueError('wrong model or role')
    if choice['finish_reason']!='stop' or msg.get('tool_calls'):
        return dict(status='truncated' if choice['finish_reason']=='length' else 'invalid_finish',passed=False)
    text=msg.get('content')
    if not isinstance(text,str) or not text or len(text)>3072:
        return dict(status='invalid_output',passed=False)
    try:
        if name in PYTHON:
            if text.strip().startswith('```'):
                raise ValueError('unexpected Markdown')
            return coding.grade(PYTHON[name], text)
        if name=='two_file_fix':
            patch=fidelity.strict_json(text)
            if type(patch)!=dict or patch.keys()!=FILES.keys() or not all(type(v) is str for v in patch.values()):
                raise ValueError('wrong patch filenames or contents')
            checks=[]
            for key,task in FILES.items():
                args=['price','qty'] if key=='pricing.py' else ['total','pct']
                fn=ast.parse(patch[key].strip()).body
                if (len(fn)!=1 or not isinstance(fn[0],ast.FunctionDef) or
                        [arg.arg for arg in fn[0].args.args]!=args or
                        len(fn[0].body)!=1 or not isinstance(fn[0].body[0],ast.Return)):
                    raise ValueError('expected original signature and a single return function')
                checks.append(dict(file=key,**coding.grade(task,patch[key])))
            if any(c['status']=='unsupported' for c in checks):
                return dict(status='unsupported', passed=False, checks=checks)
        elif name=='typescript':
            checks=typescript(text)
        elif name in ('sql_totals','sql_debug'):
            checks=[sqlite_query(text,name,i) for i in range(2)]
        else:
            raise KeyError(name)
        passed=all(c['passed'] for c in checks)
        return dict(status='pass' if passed else 'incorrect',passed=passed,checks=checks)
    except (coding.Unsupported, RecursionError, MemoryError) as error:
        return dict(status='unsupported',passed=False,reason=str(error))
    except (SyntaxError, ValueError, sqlite3.Error) as error:
        return dict(status='incorrect',passed=False,reason=str(error))


def _payload(model_alias, salt, messages, limit, options):
    return bench.answer_budget(dict(model=model_alias,messages=messages,**SETTINGS,max_tokens=limit,
                                    cache_salt=salt,**options))


def _followup(messages, reply):
    # Return only the known fixture after exact typed argument validation.
    # Never open a model-selected path or invoke a program.
    call=reply['choices'][0]['message']['tool_calls'][0]
    return (messages+[dict(role='assistant',content='',tool_calls=[call]),
                      dict(role='tool',tool_call_id=call['id'],content=LOG[LOOKUP['line']-1])],
            FOLLOWUP_LIMIT,dict(tools=[fidelity.LOOKUP],tool_choice='none'))


def run(base, model_alias, path):
    address=fidelity.endpoint(base)
    if model_alias not in {t.alias for t in TARGETS.values()}:
        raise ValueError('unknown local model')
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    data=dict(version=VERSION,prompt_sha256=PROMPT_SHA,model=model_alias,base=base,
              cases=[],correct=0,total=len(CASES),completed=False,errors=0,requests=0)
    with path.open('x') as f:
        json.dump(data,f)
    nonce=secrets.token_hex(8)

    def save():
        with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write('\n')
        os.replace(f.name,path)

    def ask(turns, kind, messages, limit, options):
        payload=_payload(model_alias,f'release-{nonce}-{name}',messages,limit,options)
        turn=dict(payload=payload,passed=False,status='error')
        turns.append(turn)
        data['requests']+=1
        try:
            reply=turn['response']=fidelity.send(address,turn,360)
            turn.update(coding._measure(reply,bool(len(turns)>1)))
            turn.update(score(kind,model_alias,reply))
        except (ValueError,TypeError,KeyError,AttributeError,IndexError,RecursionError,ArithmeticError,
                OSError,http.client.HTTPException) as exc:
            data['errors']+=1
            turn.update(error=repr(exc))
            if isinstance(exc,(OSError,http.client.HTTPException)) or turn.get('http_status',0)>=500:
                data['aborted']=repr(exc)
        return turn

    for name,(prompt,limit,options) in CASES.items():
        case=dict(name=name,turns=[],passed=False)
        data['cases'].append(case)
        messages=[fidelity.user(prompt)]
        first=ask(case['turns'],name,messages,limit,options)
        if name=='tool_debug' and first['passed']:
            save()
            ask(case['turns'],'tool_answer',*_followup(messages,first['response']))
        case['passed']=all(t['passed'] for t in case['turns'])
        case['status']=next((t['status'] for t in case['turns'] if not t['passed']),'pass')
        data['correct']+=int(case['passed'])
        save()
        if 'aborted' in data:
            return data
    data['completed']=True
    save()
    return data


def _canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def _native_capture(directory):
    """Reconstruct the exact requests and recompute grades before comparing a native pair."""
    def require(valid, reason):
        if not valid:
            raise ValueError(f'{directory}: {reason}')

    directory=Path(directory)
    raw=(directory/'coding.json').read_bytes()
    session_raw=(directory/'session.json').read_bytes()
    run=fidelity.strict_json(raw)
    session=fidelity.strict_json(session_raw)
    model=TARGETS['qwen4'].alias
    require(session['phase']=='native-coding' and session['completed'] is True and
            not session.get('guard') and not session['remaining'] and not any(session['logs'].values()),
            'native session was not clean')
    require(run['completed'] is True and not run['errors'] and run['version']==VERSION and
            run['model']==model and run['prompt_sha256']==PROMPT_SHA and
            run['total']==len(CASES) and [c['name'] for c in run['cases']]==list(CASES),
            'incomplete or incompatible capture')
    require(_canonical(session['coding'])==_canonical({k:v for k,v in run.items() if k!='cases'}),
            'capture and session metadata differ')
    args=session['args'].copy()
    port=args.index('--port')
    require(run['base']==f'http://127.0.0.1:{args[port+1]}' and '--no-cache-prompt' in args,
            'wrong server or prompt caching enabled')
    args[port+1]='<port>'
    dflash='--dflash2' in args
    if dflash:
        args.remove('--dflash2')

    outputs={}
    correct=0
    prefix=None
    drafts=dict(draft_n=0,draft_n_accepted=0,draft_verification_steps=0)
    drafted_turns=0
    for case in run['cases']:
        name=case['name']
        prompt,limit,options=CASES[name]
        messages=[fidelity.user(prompt)]
        turns=case['turns']
        require(len(turns)==1 or name=='tool_debug' and len(turns)==2, f'{name} count')
        for index,turn in enumerate(turns):
            kind='tool_answer' if index else name
            payload=deepcopy(turn['payload'])
            salt=payload['cache_salt']
            if prefix is None:
                prefix=salt.removesuffix(name)
                require(re.fullmatch('release-[0-9a-f]{16}-',prefix), 'invalid cache salt')
            expected=_payload(model,prefix+name,messages,limit,options)
            require(_canonical(expected)==_canonical(payload), f'{kind} request changed')
            reply=turn['response']
            require(turn['http_status']==200 and ('stream' not in payload or
                    _canonical(fidelity.join_stream(turn['raw'],model))==_canonical(reply)),
                    f'{kind} invalid HTTP or streamed reply')
            usage=reply['usage']
            timing=reply['timings']
            # A launcher flag alone cannot prove the runtime used speculation.
            # Native serial responses omit the three draft counters entirely.
            counters={k:timing.get(k,0) for k in drafts}
            require(all(type(n) is int and n>=0 for n in counters.values()) and
                    counters['draft_n_accepted']<=counters['draft_n'] and
                    counters['draft_verification_steps']<=counters['draft_n'],
                    f'{kind} invalid draft counters')
            for key,value in counters.items():
                drafts[key]+=value
            drafted_turns+=int(counters['draft_verification_steps']>0)
            metrics=coding._measure(reply,False)
            require(timing['cache_n']==usage['prompt_tokens_details']['cached_tokens']==0
                    and timing['prompt_n']==usage['prompt_tokens']==metrics['prefill_tokens']
                    and timing['predicted_n']==usage['completion_tokens']
                    and all(metrics[key]==turn[key] for key in
                            ('cached_tokens','deduplicated_tokens','prefill_tokens','completion_tokens')),
                    f'{kind} inconsistent token or cache counters')
            grade=score(kind,model,reply)
            require(grade['passed']==turn['passed'] and grade['status']==turn['status'],
                    f'{kind} grade changed')
            choices=deepcopy(reply['choices'])
            del payload['cache_salt']
            if index:
                payload['messages'][1]['tool_calls'][0]['id']='<id>'
                payload['messages'][2]['tool_call_id']='<id>'
            if kind=='tool_debug':
                require((len(turns)==2)==grade['passed'], 'missing or improper tool follow-up')
                if grade['passed']:
                    messages,limit,options=_followup(messages,reply)
                    choices[0]['message']['tool_calls'][0]['id']='<id>'
            outputs[kind]=dict(request=payload,choices=choices,usage=usage,status=grade['status'])
        correct+=int(all(t['passed'] for t in turns))
    require(run['requests']==len(outputs) and run['correct']==correct, 'incorrect aggregate')
    require(drafted_turns>0 if dflash else not any(drafts.values()),
            'native draft counters contradict launch settings')
    summary=dict(path=str(directory),sha256=hashlib.sha256(raw).hexdigest(),
                 session_sha256=hashlib.sha256(session_raw).hexdigest(),dflash2=dflash,
                 correct=correct,requests=len(outputs),drafted_turns=drafted_turns,**drafts)
    return summary,args,prefix,outputs


def compare_native(left,right):
    """Compare all choices, finish reasons and usage, excluding transport IDs and timings."""
    a,settings,nonce,first=_native_capture(left)
    b,other,second_nonce,second=_native_capture(right)
    if a['dflash2']==b['dflash2']:
        raise ValueError('require one native serial and one DFlash2 run')
    if settings!=other or nonce==second_nonce:
        raise ValueError('launch settings differ or duplicate run salt')
    rows={}
    for name in dict.fromkeys([*first,*second]):
        x,y=first.get(name,{}),second.get(name,{})
        rows[name]=dict(status=[x.get('status'),y.get('status')],**{
            f'same_{k}': _canonical(x.get(k))==_canonical(y.get(k)) for k in ('request','choices','usage')})
    comparable=all(r['same_request'] for r in rows.values())
    equal=comparable and all(r['same_choices'] and r['same_usage'] for r in rows.values())
    return dict(version=VERSION,prompt_sha256=PROMPT_SHA,captures=[a,b],cases=rows,
                cached_tokens=0,comparable=comparable,equal=equal)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--model',choices=TARGETS)
    mode.add_argument('--compare',nargs=2,metavar=('LEFT','RIGHT'),type=Path)
    parser.add_argument('--base',default='http://127.0.0.1:8080')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.compare:
        report=compare_native(*args.compare)
        with args.out.open('x') as stream:
            json.dump(report,stream,indent=2,allow_nan=False)
            stream.write('\n')
        print(json.dumps(report),flush=True)
        raise SystemExit(int(not report['equal']))
    report=run(args.base,TARGETS[args.model].alias,args.out)
    print(json.dumps({k:v for k,v in report.items() if k!='cases'}),flush=True)
    raise SystemExit(int(not report['completed'] or report['errors']>0))
