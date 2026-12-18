"""Host admission tests and a gated tiny-model parity test for the media worker."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import media_wan as wan


class WanHostTests(unittest.TestCase):
    def test_template_geometry_and_defaults(self):
        p = wan.validate(dict(prompt='A tree in the wind'))
        self.assertEqual((p['width'], p['height'], p['frames'], p['steps']), (320, 192, 9, 12))
        self.assertTrue(p['stream_projections'])
        self.assertEqual(p['sample_shift'], 5.0)
        self.assertEqual(wan.validate(dict(prompt='x', sample_shift=8.5))['sample_shift'], 8.5)
        for frames in (1, 5, 17, 33, 81, 129):
            q = wan.validate(dict(prompt='x', frames=frames, steps=33, fps=23.976))
            self.assertEqual((q['frames'], q['steps'], q['fps']), (frames, 33, 23.976))
        wan.validate(dict(prompt='test', negative_prompt='noise', guidance=4.5, seed=0))
        wan.validate(dict(prompt='test', guidance=1))

    def test_reject_invalid_instead_of_silently_modifying(self):
        for key, value in [('prompt', ''), ('prompt', 10), ('negative_prompt', None),
                           ('width', 31), ('height', 160.0), ('width', 16400),
                           ('frames', 0), ('frames', 4), ('frames', 4097),
                           ('steps', -1), ('steps', True), ('seed', 2**64), ('seed', -1),
                           ('guidance', .9), ('guidance', float('nan')),
                           ('sample_shift', None), ('sample_shift', True), ('sample_shift', 0),
                           ('sample_shift', -1), ('sample_shift', float('inf')), ('sample_shift', '8'),
                           ('sample_shift', float('nan')), ('sample_shift', 1e6), ('sample_shift', 1e-60),
                           ('fps', float('inf')), ('fps', 0), ('vae_tile', 1),
                           ('export_frames', 'false'),('stream_projections',1)]:
            with self.subTest(key=key, val=value), self.assertRaises(ValueError):
                wan.validate({'prompt':'test', key:value})
        with self.assertRaisesRegex(ValueError, 'negative prompt'):
            wan.validate(dict(prompt='test', negative_prompt='noise', guidance=1))

    def test_admission_without_mlx_or_weights(self):
        p = dict(prompt='x',width=512,height=320,frames=33)
        self.assertGreater(wan.estimate_bytes(p), 8*wan.GB)
        self.assertLess(wan.estimate_bytes(dict(prompt='x')), 5*wan.GB)
        self.assertLess(wan.estimate_bytes(dict(p, width=384, height=224)), 6*wan.GB)
        self.assertLess(wan.estimate_bytes(dict(p, vae_tile=True)), 5*wan.GB)
        self.assertGreater(wan.estimate_bytes(dict(p, width=832, height=480)), 8*wan.GB)
        long = dict(p, frames=513)
        self.assertGreater(wan.estimate_bytes(long, resident_control=True), wan.estimate_bytes(long))
        with patch.object(wan, '_import_runtime', side_effect=AssertionError):
            for limit in (4*wan.GB, 5*wan.GB, 8*wan.GB+1):
                with self.subTest(limit=limit), self.assertRaises(ValueError):
                    wan.generate(p, '/missing', '/missing', limit, None)

    def test_m1_decoder_estimates_cover_observed_mlx_and_cpu_reserve(self):
        for width,height,frames,peak in [(192,112,5,1467089798),(320,192,9,3185329022),
                                        (320,192,17,3185673086)]:
            p=dict(prompt='x',width=width,height=height,frames=frames)
            self.assertGreater(wan.estimate_bytes(p),peak+10**9)

    def test_only_exact_blocks_and_order(self):
        keys = ['blocks.1.v', 'trunk.weight', 'blocks.0.q', 'blocks.1.k']
        self.assertEqual(wan._groups(keys, 2), ([['blocks.0.q'], ['blocks.1.v', 'blocks.1.k']],
                                                ['trunk.weight']))
        for invalid in ['blocks.01.w', 'blocks.2.w', 'blocks.0.', 'blocks.x', 'blocks.-1.w']:
            with self.subTest(key=invalid), self.assertRaises(ValueError):
                wan._groups(keys+[invalid], 2)
        with self.assertRaisesRegex(ValueError, 'missing blocks'):
            wan._groups(keys, 3)
        self.assertEqual(wan._local({'blocks.1.q.w':5}, 1), {'q.w':5})
        with self.assertRaises(ValueError):
            wan._local({'blocks.10.q.w':5}, 1)

    def test_manifest_identity(self):
        cfg = dict(model_type='t2v', model_version='2.1', dim=1536, ffn_dim=8960,
                   num_layers=30, num_heads=12, text_dim=4096, in_dim=16, out_dim=16,
                   vae_z_dim=16, vae_stride=[4, 8, 8], dual_model=False)
        meta = dict(format=1, variant=wan.VARIANT, config=cfg, parts={
            'dit':dict(quant=wan.Q8, n_blocks=30), 'text_encoder':dict(quant=wan.Q8, n_blocks=24),
            'vae':dict(kind='wan2.1', dtype='F32')})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'shuttrr.json').write_text(json.dumps(meta))
            self.assertEqual(wan._manifest(root), cfg)
            meta['parts']['dit']['quant'] = dict(bits=4, group_size=64)
            (root/'shuttrr.json').write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, 'Q8'):
                wan._manifest(root)

    def test_export_command(self):
        p = wan.validate(dict(prompt='x', width=320, height=512, fps=23.976))
        cmd = wan._mp4_command('ffmpeg', Path('/output/video.mp4'), p)
        self.assertEqual(cmd[cmd.index('-s:v')+1], '320x512')
        self.assertEqual(cmd[cmd.index('-r')+1], '23.976')
        self.assertIn('pipe:0', cmd)
        self.assertIn('libx264', cmd)
        self.assertIn('-n', cmd)
        self.assertNotIn('x', cmd)


@unittest.skipUnless(os.getenv('Q4_TEST_WAN_MLX') == '1',
                     'requires exclusive, guarded MLX test worker')
class WanMetalTests(unittest.TestCase):
    def setUp(self):
        mx = wan._import_runtime()
        self.mx = mx
        old_limit = mx.set_memory_limit(min(mx.get_memory_limit(), 384_000_000))
        old_cache = mx.set_cache_limit(0)
        self.addCleanup(mx.set_memory_limit, old_limit)
        self.addCleanup(mx.set_cache_limit, old_cache)
        mx.reset_peak_memory()

    def tearDown(self):
        self.mx.synchronize()
        self.assertLess(self.mx.get_peak_memory(), 384_000_000)

    def test_tiny_q8_text_equal_reference(self):
        """Compare row-gather and grouped positive/negative reads with upstream."""
        mx = self.mx
        from mlx.utils import tree_flatten
        from media_stream import StreamingWeights
        from shutter.core.text_encode import encode_ids, _dequantize_lazy
        from shutter.families.wan.model.text_encoder import T5Encoder

        mx.random.seed(36)
        cfg = dict(vocab_size=512, dim=64, dim_attn=64, dim_ffn=128, num_heads=4,
                   num_layers=2, num_buckets=32, shared_pos=False)
        weights = {}
        for k,v in tree_flatten(T5Encoder(**cfg).parameters()):
            if v.ndim != 2 or v.shape[1] < 64:
                weights[k] = v
                continue
            q,s,b = mx.quantize(v.astype(mx.bfloat16), **wan.Q8)
            prefix = k.removesuffix('.weight')
            weights.update({k:q, prefix+'.scales':s, prefix+'.biases':b})
        sequences = [[40,17,17,4,1], [4,1]]
        with tempfile.TemporaryDirectory() as folder:
            mx.save_safetensors(str(Path(folder)/'tiny.safetensors'), weights)
            with StreamingWeights(folder, 384_000_000) as reader:
                out = wan._encode(reader, sequences, lambda *_:None,
                                  dim=64, hidden=128, heads=4, layers=2)
                self.assertEqual(reader.stats()['blocks'], 2)
                self.assertLess(reader.stats()['logical_bytes'], sum(v.nbytes for v in weights.values()))
            with StreamingWeights(folder,384_000_000) as reader:
                compact=wan._encode(reader,sequences,lambda *_:None,dim=64,hidden=128,heads=4,
                                    layers=2,stream_projections=True)
                self.assertEqual(reader.stats()['blocks'],2*2*7)
                for actual,original in zip(compact,out):
                    self.assertTrue(mx.array_equal(original,actual).item())
        for ids, result in zip(sequences, out):
            toks = mx.array([ids+[0]*(512-len(ids))])
            mask = mx.array([[1]*len(ids)+[0]*(512-len(ids))])
            reference = encode_ids(T5Encoder(**cfg), _dequantize_lazy(weights,wan.Q8,mx),
                                   toks, mask, mx, device=mx.default_device(), upcast=mx.float32)
            self.assertTrue(mx.array_equal(reference[0,:len(ids)], result).item())

    def test_tiny_q8_dit_equal_control(self):
        """Real Metal inference with a random two-layer DiT. No checkpoint/download."""
        mx = self.mx
        from media_stream import StreamingWeights
        from mlx.utils import tree_flatten
        from shutter.families.wan.model.dit import WanModel
        from shutter.families.wan import loader

        cfg = dict(model_type='t2v', model_version='2.1', dim=128, ffn_dim=256, num_heads=1,
                   num_layers=2, text_dim=128, vae_stride=[4,8,8], dual_model=False,
                   qk_norm=True, cross_attn_norm=True)
        mx.random.seed(127)
        with tempfile.TemporaryDirectory() as folder:
            model = WanModel(loader.model_config(cfg))
            loader.quantize_module(model, wan.Q8)
            weights = {k: v for k,v in tree_flatten(model.parameters()) if k not in loader.COMPUTED}
            mx.save_safetensors(str(Path(folder)/'tiny.safetensors'), weights)
            del model, weights
            embeddings = [mx.random.normal((n, cfg['text_dim'])) for n in (4, 5)]
            mx.eval(embeddings)
            for batch in (1, 2):
                p = wan.validate(dict(prompt='test', frames=5, steps=2, width=32, height=32,
                                      guidance=1.0 if batch == 1 else 5.0))
                outputs = []
                for control in (False, True):
                    with StreamingWeights(folder, 384_000_000) as reader:
                        result = wan._denoise(reader, cfg, p, embeddings[:batch], lambda *_:None,
                                             control, dict(timings={}))
                        outputs.append(result)
                        self.assertEqual(reader.stats()['blocks'], 2 if control else 4)
                        self.assertEqual(reader.stats()['prefetched_blocks'], 1 if control else 2)
                        self.assertEqual(result.shape, (16,2,4,4))
                self.assertTrue(mx.array_equal(*outputs).item())
                with StreamingWeights(folder, 384_000_000) as reader:
                    shifted = wan._denoise(reader, cfg, dict(p, sample_shift=8), embeddings[:batch],
                                           lambda *_:None, False, dict(timings={}))
                    self.assertFalse(mx.array_equal(outputs[0], shifted).item())
                    self.assertEqual(reader.stats()['blocks'], 4)


if __name__ == '__main__':
    unittest.main()
