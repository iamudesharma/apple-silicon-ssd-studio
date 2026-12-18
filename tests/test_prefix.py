"""Offline validation of incremental prompts, cache counters and CLI events."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from prefix_bench import APPENDS, QUANTITIES, extend, score
from prefix_opencode import digest, track
from prefix_report import audit


def fixture():
    text = 'Check billing'
    row = dict(length=2048, append=0, qty=7, planned=2048, suffix=text, sha256=digest(text),
               output_tokens=16, generation_tps=15, fresh=2048, cached=0, prompt_tokens=2048,
               correctness=dict(ticket_and_values=True, fix=True),
               response=dict(choices=[dict(message=dict(content='641783,20,91\nreturn price*qty'))],
                             timings=dict(prompt_n=2048, cache_n=0, predicted_n=16, predicted_ms=1000),
                             usage=dict(prompt_tokens=2048, completion_tokens=16,
                                        prompt_tokens_details=dict(cached_tokens=0)),
                             metrics=dict(cache=dict(matched_tokens=0), prefill=dict(tokens=2048),
                                          decode=dict(tokens=15))))
    for key,count in [('before',0),('after',1)]:
        row[key] = dict(instance=dict(id='worker'), metrics=dict(prefill_input_tokens=count*2048),
                        cache=dict(reused_tokens=0),requests=dict(submitted=count,completed=count))
    return dict(completed=False, settings=dict(lengths=[2048], prefix=True, ctx=4096,
                                              output=192,model='qwen4'), runs=[row], initial=row['before'])


class PrefixTest(unittest.TestCase):
    def test_cumulative(self):
        text = 'source'
        def count(s):
            return len(s.split())
        for extra,qty in zip(APPENDS,QUANTITIES[1:]):
            n = count(text)
            new = extend(text,count,n+extra,qty)
            self.assertTrue(new.startswith(text))
            self.assertIn(f'invoice(13, {qty})',new[len(text):])
            self.assertEqual(count(new)-n,extra)
            text = new
        with self.assertRaises(ValueError):
            extend(text,count,1,10)

    def test_retrieval(self):
        correct = '641783, 21, 104\nreturn qty * price'
        self.assertTrue(all(score(correct,8).values()))
        self.assertFalse(score(correct,7)['ticket_and_values'])
        self.assertFalse(score(correct.replace('*','+'),8)['fix'])
        self.assertFalse(score(correct.replace('641783','642783'),8)['ticket_and_values'])
        self.assertFalse(score('',8)['fix'])

    def test_first_visible(self):
        row = {}
        for i,value in enumerate([{'role':'assistant'},{'reasoning_content':'draft'},
                                  {'content':'  '},{'content':'answer'},{'content':'!'}]):
            track(dict(choices=[dict(delta=value)]),row,i)
        track({'usage':{'prompt_tokens':9}},row,10)
        self.assertEqual(row['stream_visible_s'],3)
        self.assertEqual(row['stream_text'],'  answer!')
        self.assertEqual(row['usage']['prompt_tokens'],9)

    def test_fail_closed(self):
        data = fixture()
        self.assertEqual(len(list(audit(data))),1)
        for key,value in [('suffix','other'),('cached',1),('fresh',2000),('planned',2001),
                          ('generation_tps',16),('output_tokens',15),('qty',11)]:
            d = fixture()
            d['runs'][0][key] = value
            with self.assertRaises(ValueError,msg=key):
                list(audit(d))
        data['runs'][0]['after']['instance']['id']='replaced'
        with self.assertRaisesRegex(ValueError,'worker changed'):
            list(audit(data))
        data = fixture()
        data['completed']=True
        with self.assertRaisesRegex(ValueError,'incomplete'):
            list(audit(data))


if __name__ == '__main__':
    unittest.main()
