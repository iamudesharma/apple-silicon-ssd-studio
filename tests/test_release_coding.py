"""Offline reference outputs and adverse fixtures for the v1 coding battery."""
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import release_coding as suite


MODEL='qwen4-35b-a3b'
PATCH={'pricing.py':'def line(price, qty): return price * qty',
       'discounts.py':'def apply(total, pct): return total * (100 - pct) // 100'}
ANSWERS={
    'streak':'''def streak(xs):
    best = current = 0
    for i in range(len(xs)):
        if i and xs[i] > xs[i-1]:
            current += 1
        else:
            current = 1
        best = max(best,current)
    return best''',
    'overlap_debug':'def overlap(a,b,c,d): return max(0, min(b,d)-max(a,c))',
    'typescript':('export function remaining(limit: number, used: number, refund: number): number {\n'
                  '    return Math.min(limit, Math.max(0, limit-used+refund));\n}'),
    'sql_totals':("SELECT a.id, COALESCE(SUM(p.cents), 0) FROM accounts a LEFT JOIN payments p "
                  "ON p.account_id=a.id AND p.status='paid' GROUP BY a.id ORDER BY a.id;"),
    'sql_debug':"SELECT job, max(id) FROM runs WHERE status='ok' GROUP BY job ORDER BY job",
    'two_file_fix':json.dumps(PATCH),
    'trace':'14|4|3',
    'structured':'{"failed":3,"last":"api"}',
    'tool_debug':'',
    'tool_answer':'scheduler.py:17',
}


def fixture(case, model=MODEL, content=None, cached=0):
    message=dict(role='assistant',content=ANSWERS[case] if content is None else content)
    end='stop'
    if case=='tool_debug':
        message['tool_calls']=[dict(id='req1',type='function',function=dict(
            name='lookup',arguments='{"line":2, "filename":"ci/build.log"}'))]
        end='tool_calls'
    return dict(model=model,choices=[dict(index=0,message=message,finish_reason=end)],
                usage=dict(prompt_tokens=111,completion_tokens=12),
                timings=dict(cache_n=cached,prompt_ms=600,predicted_n=12,predicted_ms=2000),
                metrics=dict(cache=dict(deduplicated_tokens=0),prefill=dict(tokens=111-cached),
                             decode=dict(tokens=11),request_latency=dict(ttft_ms=725)))


def grade(case,text):
    return suite.score(case,MODEL,fixture(case,content=text))


class Grading(unittest.TestCase):
    def test_frozen_prompts_and_valid_fixtures(self):
        self.assertEqual(suite.PROMPT_SHA,'3b5852db2c854de9ec19ceba0ef1216e6f0a20ecfda8ef1dfadb635135683771')
        self.assertEqual(set(ANSWERS),set(suite.CASES)|{'tool_answer'})
        for name,answer in ANSWERS.items():
            with self.subTest(name=name):
                result=grade(name,answer)
                self.assertTrue(result['passed'],result)
                json.dumps(result,allow_nan=False)

    def test_failure_and_truncation_never_count(self):
        for name in ANSWERS:
            reply=fixture(name)
            reply['choices'][0]['finish_reason']='length'
            self.assertFalse(suite.score(name,MODEL,reply)['passed'])
            with self.assertRaises(ValueError):
                suite.score(name,'other',fixture(name))
        for name,answer in [
            ('streak',ANSWERS['streak'].replace(' > ', ' >= ')),
            ('overlap_debug','def overlap(a,b,c,d): return min(b,d)-max(a,c)'),
            ('two_file_fix',json.dumps({**PATCH,'discounts.py':'def apply(total,pct): return total-pct'})),
            ('typescript',ANSWERS['typescript'].replace('limit-used+refund','limit-used')),
            ('sql_totals', ANSWERS['sql_totals'].replace('LEFT JOIN','JOIN')),
            ('sql_totals', ANSWERS['sql_totals'].replace('SUM(p.cents)','SUM(DISTINCT p.cents)')),
            ('sql_debug', ANSWERS['sql_debug'].replace("WHERE status='ok'","")),
            ('sql_debug', ANSWERS['sql_debug']+' DESC'),
            ('trace',ANSWERS['trace']+'\n'),
            ('structured','{"failed":true,"last":"api"}'),
            ('structured','{"last":"lint","last":"api","failed":3}'),
            ('tool_answer','scheduler.py:17.'),
        ]:
            with self.subTest(name=name,answer=answer):
                self.assertFalse(grade(name,answer)['passed'])

    def test_sql_denies_file_access_extras_and_op_budget(self):
        for query in [
            "ATTACH DATABASE 'file:foo' AS foo",
            "SELECT 1; SELECT 2",
            "SELECT name FROM sqlite_schema",
            "SELECT load_extension('missing')",
            "SELECT randomblob(5000000)",
            "SELECT name FROM pragma_table_list",
            "SELECT count(*) FROM "+', '.join(f'runs t{i}' for i in range(14)),
            "SELECT 1"+' '*2100]:
            with self.subTest(query=query),self.assertRaises((sqlite3.Error,suite.coding.Unsupported)):
                suite.sqlite_query(query,'sql_debug',0)
        for q in ("SELECT x'00',1", "SELECT 'a',1e999", "SELECT 'a',NULL"):
            result=grade('sql_debug',q)
            self.assertFalse(result['passed'])
            json.dumps(result,allow_nan=False)

    def test_typescript_grammar_closed_even_for_unused_fields(self):
        for expr in ['eval(1)', 'Math.min(1,__proto__)', 'Math.max(1,process.exit())',
                     'used--', '++limit', 'limit**refund', '2*9007199254740991',
                     'Math.min(3, __import__(1))', 'limit; throw 1', '\nlimit']:
            with self.subTest(expr=expr):
                text=ANSWERS['typescript'].replace('Math.min(limit, Math.max(0, limit-used+refund))',expr)
                self.assertFalse(grade('typescript',text)['passed'])

    def test_multifile_patch_is_inert_and_exact(self):
        for patch_data in [
            {**PATCH,'other.py':'pass'},
            {'pricing.py':PATCH['pricing.py']},
            {**PATCH,'pricing.py':'def line(price,qty): return price*qty if 1 else open("x")'},
            {**PATCH,'pricing.py':'def line(a,b): return a*b'},
            {**PATCH,'pricing.py':PATCH['pricing.py']+'\nprint(11)'},
            {**PATCH,'pricing.py':'@dangerous\n'+PATCH['pricing.py']},
            {'../pricing.py':PATCH['pricing.py'],'discounts.py':PATCH['discounts.py']}]:
            self.assertFalse(grade('two_file_fix',json.dumps(patch_data))['passed'])
        self.assertFalse(grade('overlap_debug','def overlap(a,b,c,d): return eval(1)')['passed'])


class Runner(unittest.TestCase):
    @patch('release_coding.fidelity.send')
    def test_native_pairs_require_matching_fresh_requests_and_tool_history(self,send):
        def capture(directory,port,spec):
            cases=iter(ANSWERS)

            def native(address,turn,timeout):
                case=next(cases)
                turn['http_status']=200
                reply=fixture(case)
                reply['timings'].update(prompt_n=111,predicted_ms=1234+port)
                if spec and case=='streak':
                    reply['timings'].update(draft_n=10,draft_n_accepted=5,draft_verification_steps=2)
                reply['usage'].update(prompt_tokens_details={'cached_tokens':0})
                if case=='tool_debug':
                    msg=reply['choices'][0]['message']
                    msg['tool_calls'][0].update(index=0,id=f'caller-{port}')
                    event=dict(model=MODEL,id=f'event-{port}',
                               choices=[dict(index=0,delta=msg,finish_reason='tool_calls')],
                               usage=reply['usage'],timings=reply['timings'])
                    turn['raw']='data: '+json.dumps(event)+'\n\ndata: [DONE]\n'
                    return suite.fidelity.join_stream(turn['raw'],MODEL)
                return reply

            send.side_effect=native
            result=suite.run(f'http://127.0.0.1:{port}',MODEL,directory/'coding.json')
            session=dict(completed=True,remaining=[],logs={},phase='native-coding',
                         args=['run.py','--port',str(port),'--no-cache-prompt']+(['--dflash2'] if spec else []),
                         coding={k:v for k,v in result.items() if k!='cases'})
            (directory/'session.json').write_text(json.dumps(session))

        with tempfile.TemporaryDirectory() as work:
            left,right=Path(work)/'left',Path(work)/'right'
            capture(left,8100,False)
            capture(right,8101,True)
            result=suite.compare_native(left,right)
            self.assertTrue(result['equal'])
            self.assertTrue(result['comparable'])
            self.assertEqual(len(result['cases']),10)
            serial,dflash=result['captures']
            self.assertEqual((serial['draft_n'],serial['drafted_turns']),(0,0))
            self.assertEqual((dflash['draft_n'],dflash['draft_n_accepted'],
                              dflash['draft_verification_steps'],dflash['drafted_turns']),(10,5,2,1))
            for spec,other in [(False,left),(True,right)]:
                extra=Path(work)/str(spec)
                capture(extra,8102,spec)
                with self.assertRaisesRegex(ValueError,'one native serial'):
                    suite.compare_native(other,extra)
            for directory,counts in [
                (left,dict(draft_n=1)),(right,dict(draft_n=0,draft_n_accepted=0,draft_verification_steps=0)),
                (right,dict(draft_verification_steps=0)),(right,dict(draft_verification_steps=True)),
                (right,dict(draft_n=1)),(right,dict(draft_n_accepted=-1))
            ]:
                with self.subTest(directory=directory,counts=counts):
                    path=directory/'coding.json'
                    original=path.read_bytes()
                    report=json.loads(original)
                    report['cases'][0]['turns'][0]['response']['timings'].update(counts)
                    path.write_text(json.dumps(report))
                    with self.assertRaisesRegex(ValueError,'draft counters'):
                        suite.compare_native(left,right)
                    path.write_bytes(original)
            path=right/'coding.json'
            original=path.read_bytes()
            report=json.loads(original)
            msg=report['cases'][0]['turns'][0]['response']['choices'][0]['message']
            msg['content']+='\n'
            path.write_text(json.dumps(report))
            result=suite.compare_native(left,right)
            self.assertFalse(result['equal'])
            self.assertTrue(result['comparable'])
            self.assertFalse(result['cases']['streak']['same_choices'])
            for location,changes in [
                ('payload',{'temperature':False}),
                ('payload',{'messages':[{'role':'user','content':'changed'}]}),
                ('cache',{'cached_tokens':4}),('tool',{'tool_call_id':'foreign-id'})
            ]:
                with self.subTest(location=location),self.assertRaises(ValueError):
                    cases=json.loads(original)['cases']
                    first=cases[0]['turns'][0]
                    target={'payload':first['payload'],'cache':first['response']['usage']['prompt_tokens_details'],
                            'tool':cases[-1]['turns'][1]['payload']['messages'][-1]}[location]
                    target.update(changes)
                    path.write_text(json.dumps({**json.loads(original),'cases':cases}))
                    suite.compare_native(left,right)
            path.write_bytes(original)
            with self.assertRaises(ValueError):
                suite.compare_native(right,right)

    @patch('release_coding.fidelity.send')
    def test_http_5xx_stops_collection(self,send):
        def unavailable(address,turn,timeout):
            turn['http_status']=503
            raise ValueError('HTTP 503')
        send.side_effect=unavailable
        with tempfile.TemporaryDirectory() as work:
            out=Path(work)/'partial'
            result=suite.run('http://127.0.0.1:8080',MODEL,out)
            self.assertFalse(result['completed'])
            self.assertEqual((result['requests'],result['errors']),(1,1))
            self.assertIn('503',json.loads(out.read_bytes())['aborted'])

    @patch('release_coding.fidelity.send')
    def test_matched_models_and_tool_result(self,send):
        with tempfile.TemporaryDirectory() as work:
            both=[]
            for alias in (MODEL,'inkling-2-mini'):
                with self.subTest(model=alias):
                    out=Path(work)/alias
                    send.side_effect=[fixture(case,alias,cached=48 if case=='tool_answer' else 0)
                                      for case in ANSWERS]
                    result=suite.run('http://localhost:8080/v1',alias,out)
                    self.assertTrue(result['completed'])
                    self.assertEqual((result['correct'],result['total'],result['requests'],result['errors']),(9,9,10,0))
                    saved=json.loads(out.read_bytes())
                    self.assertEqual(saved['correct'],9)
                    calls=[row['payload'] for case in saved['cases'] for row in case['turns']]
                    self.assertEqual(calls[-1]['messages'][-1],dict(role='tool',tool_call_id='req1',content=suite.LOG[1]))
                    self.assertTrue(calls[-2]['stream'])
                    self.assertEqual(calls[-1]['cache_salt'],calls[-2]['cache_salt'])
                    self.assertEqual(len({c['cache_salt'] for c in calls}),9)
                    self.assertTrue(all(c['temperature']==0 and c['seed']==42 for c in calls))
                    if alias=='inkling-2-mini':
                        self.assertTrue(all(c['thinking_token_budget']==0 for c in calls))
                    both.append([c['messages'] for c in calls])
                    with self.assertRaises(FileExistsError):
                        suite.run('http://localhost:8080',alias,out)
            self.assertEqual(*both)

    @patch('release_coding.fidelity.send')
    def test_tool_mismatch_never_dereferenced(self,send):
        bad=fixture('tool_debug')
        fn=bad['choices'][0]['message']['tool_calls'][0]['function']
        fn['arguments']='{"filename":"../oops","line":2}'
        send.side_effect=[fixture(case) for case in list(suite.CASES)[:-1]]+[bad]
        with tempfile.TemporaryDirectory() as work:
            result=suite.run('http://localhost:8080',MODEL,Path(work)/'data')
        self.assertEqual(result['requests'],9)
        self.assertEqual(result['correct'],8)
        self.assertFalse(result['cases'][-1]['passed'])

    @patch('release_coding.fidelity.send')
    def test_no_external_endpoint_and_partial_capture(self,send):
        with tempfile.TemporaryDirectory() as work:
            out=Path(work)/'result'
            with self.assertRaises(ValueError):
                suite.run('https://example.org',MODEL,out)
            send.assert_not_called()
            send.side_effect=[fixture('streak',cached=12),ConnectionError('closed')]
            result=suite.run('http://127.0.0.1:8090',MODEL,out)
            self.assertEqual(send.call_count,2)
            self.assertEqual(result['errors'],2)
            self.assertEqual(result['correct'],0)
            self.assertFalse(result['completed'])
            self.assertIn('unexpected prompt reuse',result['cases'][0]['turns'][0]['error'])
            self.assertIn('closed',json.loads(out.read_bytes())['aborted'])


if __name__=='__main__':
    unittest.main()
