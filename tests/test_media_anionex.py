"""Small host checks and opt-in Metal comparisons on the original Q8 tensors."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import media_anionex as stream
import media_arrow_bench as bench
import media_guard as guard


class StreamingTests(unittest.TestCase):
    def test_duplicate_routes_are_reconstructed_in_original_order(self):
        ids=[63,1,11,40,4,38,63,0,5,34,1,2]
        rows,mapping=stream.compact_routes(ids)
        self.assertEqual(rows,sorted(set(ids)))
        self.assertEqual([rows[k] for k in mapping],ids)

    def test_separate_admission_plans_retain_guard(self):
        self.assertGreaterEqual(stream.ADMISSION*guard.MIB,
                                stream.MLX_LIMIT+stream.CPU_RESERVE+768*guard.MIB)
        self.assertLess(stream.ADMISSION,bench.ADMISSION)
        self.assertEqual(guard.LIMITS['performance'],8_000_000_000)

    def test_inner_mlx_guard_stops_over_budget(self):
        stream._check_peak(SimpleNamespace(get_peak_memory=lambda:stream.MLX_LIMIT))
        with self.assertRaisesRegex(MemoryError,'MLX'):
            stream._check_peak(SimpleNamespace(get_peak_memory=lambda:stream.MLX_LIMIT+1))

    @unittest.skipUnless(os.environ.get('Q4_TEST_ANIONEX_MLX')=='1','isolated Apple Metal trial')
    def test_checkpoint_parity(self):
        bench.check_pair()
        bench.wait_for_memory(stream.ADMISSION,180)
        metrics={}
        with tempfile.TemporaryDirectory(dir=bench.ROOT/'.deps') as temp:
            path=Path(temp)
            try:
                result=guard.supervise('vectorize',{'profile':'performance'},path,
                                       lambda:False,lambda *_:None,metrics,
                                       min_available_mib=stream.ADMISSION,
                                       worker_program=(bench.PYTHON, Path(__file__).resolve()))
            except Exception:
                if (path/'worker.log').exists():
                    print((path/'worker.log').read_text()[-1800:])
                raise
        print(json.dumps({'checks':result,'monitor':metrics},sort_keys=True))
        self.assertTrue(all(result.values()))
        self.assertTrue(metrics['process_group_released'])
        self.assertEqual(metrics['swapout_delta_mib'],0)


def compare(kind,p,folder,budget,progress,control):
    # This test never loads a resident model. Compare one actual routed layer at a time.
    sys.path.insert(0,str(bench.SRC/'src'))
    import mlx.core as mx
    mx.set_memory_limit(min(mx.get_memory_limit(),stream.MLX_LIMIT))
    mx.set_cache_limit(32*1024**2)
    from unlimited_svg_mlx.model import ModelConfig, OfficialMoE
    from unlimited_svg_mlx.weights import quantize
    from unlimited_svg_mlx.head import GreedyHead
    from mlx_vlm.models.deepseekocr.language import DeepseekV2Model
    from media_stream import StreamingWeights
    mx.random.seed(42)
    checks={}
    with StreamingWeights(bench.MODEL,budget) as reader, \
            patch.object(mx,'load',side_effect=AssertionError('No whole-shard loads')):
        cfg=ModelConfig.from_dict(stream.layout(reader,bench.MODEL)).text_config
        for level in (1,11):
            prefix=f'{stream.LANG}layers.{level}.mlp.'
            moe=OfficialMoE(cfg)
            quantize(moe)
            moe.eval()
            stream._replace(moe,prefix,reader.load([k for k in reader.keys() if k.startswith(prefix)]))
            moe.gate.weight=moe.gate.weight.astype(mx.float32)
            inputs=[mx.random.normal((1,n,1280)).astype(mx.bfloat16) for n in (1,17,128)]
            expected=[moe(x) for x in inputs]
            mx.eval(*expected)
            cache=stream.RowCache(32*stream.MIB)
            rows=stream.ExpertRows(reader,moe.switch_mlp,prefix+'switch_mlp.',cache,
                                    dict(full_layer_reads=0,routed_calls=0,routed_slots=0,selected_rows=0))
            stream._detach(moe.switch_mlp,rows.local)
            moe.switch_mlp=rows
            for i in [0,0,1,2]:
                actual=moe(inputs[i])
                checks[f'layer_{level}_length_{inputs[i].shape[1]}_hits_{cache.hits}']=mx.array_equal(
                    expected[i],actual).item()
            checks[f'layer_{level}_cache_hits']=cache.hits>0
            del rows,moe,cache,inputs,expected,actual
            mx.clear_cache()
        cfg.num_hidden_layers=0
        # This shell uses the exact embedding path recognized by the pinned quantizer.
        import mlx.nn as nn
        shell=nn.Module()
        shell.language_model=nn.Module()
        shell.language_model.model=DeepseekV2Model(cfg)
        quantize(shell)
        shell.eval()
        prefix=stream.LANG+'embed_tokens.'
        stream._replace(shell,'',reader.load([prefix+k for k in stream.PARTS]))
        ids=mx.array([[0,1,128815,42,42]])
        checks['embedding_rows']=mx.array_equal(shell.language_model.model.embed_tokens(ids),
                                               stream.Embeddings(reader)(ids)).item()
        del shell
        mx.clear_cache()
        # Check the original screen and Q8 rescore, including a shorter final stripe.
        head=SimpleNamespace(**{k:reader.rows('language_model.lm_head.'+k,range(768))
                              for k in stream.PARTS})
        full=GreedyHead(head,True)
        tiles=stream.screened(head,chunk=512)
        checks['proxy_and_error_tables']=all(mx.array_equal(a,b).item() for a,b in
                   zip((*full.packed,full.errors),(*tiles.packed,tiles.errors)))
        for i in range(4):
            h=mx.random.normal((1,1280)).astype(mx.bfloat16)
            checks[f'head_argmax_{i}']=mx.array_equal(full(h),tiles(h)).item()
    return checks


if __name__=='__main__':
    if sys.argv[1:2]==['vectorize']:
        from media_worker import main
        main(compare)
    else:
        unittest.main()
