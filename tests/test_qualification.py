"""Check release evidence filters using synthetic measurements only."""
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import bench
import dual_bench as dual
import peer_bench as peer
import reliability as release
from switch import HOST


class Qualification(unittest.TestCase):
    def test_tool_block_is_excluded_from_decode_time(self):
        from coding_cases import _measure
        ms=1263.513
        rate=31*1000/ms
        timings=dict(prompt_n=232,prompt_ms=1940.626,predicted_ms=ms,predicted_n=39,
                     predicted_per_second=rate,cache_n=0)
        latency=dict(first_token_to_done_ms=ms,stream_tokens_per_second=rate)
        reply=dict(usage=dict(prompt_tokens=232,completion_tokens=39),timings=timings,
                   metrics=dict(prefill=dict(tokens=232),decode=dict(tokens=31),request_latency=latency))
        measured=_measure(reply,False)
        self.assertEqual((measured['first_batch_tokens'],measured['decode_steps']),(8,31))
        self.assertAlmostEqual(measured['generation_tps'],rate)
        for key,value in [('first_token_to_done_ms',1200),('stream_tokens_per_second',30)]:
            with patch.dict(latency,{key:value}),self.assertRaises(ValueError):
                _measure(reply,False)
        for invalid in (-1,30,39,40):
            with patch.dict(reply['metrics']['decode'],tokens=invalid),self.assertRaises(ValueError):
                _measure(reply,False)

    def test_wall_clock_jump_or_sample_gap_cannot_pass_uninterrupted(self):
        for monotonic,wall in (([20,21],[100,300]),([20,26],[100,106])):
            proc=Mock()
            proc.poll.return_value=None
            stop=Mock()
            stop.is_set.return_value=False
            result=dict(samples=[],uninterrupted=True)
            with patch.object(peer,'time') as clock:
                clock.monotonic.side_effect=monotonic
                clock.time.side_effect=wall
                peer._measure(proc,result,stop)
            self.assertIn('interrupted',result['guard'])
            proc.terminate.assert_called_once()

    def test_early_refusal_uses_the_real_floor_and_keeps_first_evidence(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(dual,'available_mib',return_value=9100),\
             patch.object(dual,'pressure_high',return_value=False),patch.object(dual.socket,'socket') as listener:
            args=SimpleNamespace(model='inkling',out=Path(tmp)/'trial.json',ctx=204800,start_mib=4096)
            for _ in range(2):
                with self.assertRaisesRegex(SystemExit,'9800'):
                    dual.execute(args)
            self.assertEqual(len(list(Path(tmp).glob('*.preflight.json'))),2)
            self.assertFalse(args.out.exists())
            listener.assert_not_called()

    def test_config_requires_successful_prior_adoption_on_same_directory(self):
        with tempfile.TemporaryDirectory() as tmp,patch('cache_damage.inspect',return_value={'state_slots':1}):
            cache=Path(tmp)
            opts=SimpleNamespace(cache=cache,model='inkling',inkling_trial_sha256=None,restored=cache/'control.json')
            evidence=dict(model=opts.model,completed=True,phase='restore',args=['--cache-dir',tmp],
                          cache_identity=[cache.stat().st_dev,cache.stat().st_ino],
                          rows=dict(base=dict(cached=2016),fresh=dict(cached=0,text='COBALT')))
            opts.restored.write_text(json.dumps(evidence))
            self.assertEqual(release.config_control(opts)['text'],'COBALT')
            for change in (dict(phase='stress'),dict(model='qwen4'),dict(completed=False),
                           dict(cache_identity=[0,0]),dict(args=['--cache-dir',tmp,'--verify-rows','all'])):
                opts.restored.write_text(json.dumps({**evidence,**change}))
                with self.assertRaises(RuntimeError):
                    release.config_control(opts)

    def test_chat_rejects_wrong_or_truncated_answer_and_inconsistent_cache(self):
        def invoke(model='qwen4',finish='stop',cached=2):
            msg=dict(content='COBALT',role='assistant')
            obj=dict(model=model,choices=[dict(index=0,message=msg,finish_reason=finish)],
                     timings=dict(prompt_n=4,cache_n=2),metrics=dict(prefill=dict(tokens=2),
                     request_latency=dict(ttft_ms=5)),usage=dict(prompt_tokens=4,
                     prompt_tokens_details=dict(cached_tokens=cached)))
            with patch.object(bench.CLIENT,'open',return_value=BytesIO(json.dumps(obj).encode())):
                return release.chat('http://'+HOST,'qwen4','fixture')
        self.assertEqual(invoke()['cached'],2)
        for change in (dict(model='wrong'),dict(finish='length'),dict(cached=3)):
            with self.assertRaises(RuntimeError):
                invoke(**change)

    def test_switch_stream_needs_exact_worker_complete_choice_and_usage(self):
        def run(model='one',finish='stop',duplicate=False):
            choice=dict(index=0,delta=dict(role='assistant',content='OK'),finish_reason=finish)
            event=dict(id='a',model=model,choices=[choice]*(2 if duplicate else 1),usage=dict(prompt_tokens=2))
            raw=('data: '+json.dumps(event)+'\n\ndata: [DONE]\n\n').encode()
            with patch.object(bench,'request',return_value=BytesIO(raw)):
                return bench.streaming('url','one',strict=True)
        self.assertEqual(run(),'OK')
        for change in (dict(model='two'),dict(finish='length'),dict(finish=None),dict(duplicate=True)):
            with self.assertRaises((ValueError,RuntimeError)):
                run(**change)

    def test_switch_tool_requires_exact_single_typed_call(self):
        def run(count=1,finish='tool_calls',arguments='{"filename":"main.cpp"}'):
            item=dict(id='c',type='function',function=dict(name='lookup',arguments=arguments))
            msg=dict(role='assistant',tool_calls=[item]*count)
            reply=dict(model='one',choices=[dict(index=0,message=msg,finish_reason=finish)])
            with patch.object(bench,'call',return_value=reply):
                return bench.tool_test('url','one',strict=True)['pass']
        self.assertTrue(run())
        self.assertFalse(run(count=2))
        self.assertFalse(run(finish='length'))
        self.assertFalse(run(arguments='{"filename":"other","filename":"main.cpp"}'))

    def test_disconnect_does_not_count_without_worker_confirmation(self):
        status=dict(busy=False,cancelled=0)
        read=Mock(return_value=dict(active_requests=[],requests=dict(cancelled=0)))
        with patch.object(release,'owned_reader',return_value=read),patch.object(release,'abort_stream'),\
             patch.object(release,'call',side_effect=[status]+[dict(status,cancelled=1)]*200),\
             patch.object(release.time,'sleep'):
            with self.assertRaisesRegex(RuntimeError,'did not drain'):
                release.cancellation('url','one','',123,'generation',{})

    def test_prefill_pass_progress_before_first_commit_and_identity(self):
        def snapshot(units,request_id=8,phase='prefill'):
            return dict(scheduler=dict(prefill_units=units),active_requests=[
                dict(id=request_id,phase=phase,prompt_processed=0,prompt_tokens=3000,generated_tokens=0)])
        def probe(disconnect):
            # Older work already completed 20 passes. The current group has
            # no committed tokens even when its first pass finally completes.
            read=Mock(side_effect=[snapshot(20)]*105+[snapshot(21),disconnect])
            overflow=release.urllib.error.HTTPError('url',429,'full',{},BytesIO())
            capture={}
            with patch.object(release.http.client,'HTTPConnection'),\
                 patch.object(release.socket,'create_connection'),\
                 patch.object(release,'call',side_effect=overflow),patch.object(release.time,'sleep'):
                release.abort_prefill('http://127.0.0.1:1234','one','prompt',read,capture,before_units=20)
            return capture
        row=probe(snapshot(22))
        self.assertEqual((row['prefill_units_before'],row['prefill_units_at_progress']),(20,21))
        self.assertEqual(row['first_progress']['prompt_processed'],0)
        self.assertEqual(row['at_disconnect'][0]['id'],8)
        for changed in (snapshot(22,request_id=9),snapshot(22,phase='decode')):
            with self.assertRaisesRegex(RuntimeError,'missed prefill'):
                probe(changed)
