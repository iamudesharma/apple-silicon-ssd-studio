"""Offline Nexora tests. The opt-in device fixture uses small synthetic weights only."""
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import media_nexora as n
from media_stream import StreamingWeights


class Layout(unittest.TestCase):
    def test_pinned_shapes(self):
        shared,blocks=n.layout(n.Shape())
        tensors=[v for group in [shared,*blocks] for v in group.values()]
        self.assertEqual(len(tensors),904)
        self.assertEqual(sum(math.prod(shape)*(4 if dtype=="U32" else 2)
                             for dtype,shape in tensors),2262920192)
        self.assertEqual(n.Shape().kv_per_token,147456)

    def test_no_tokenizer_substitution(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/"config.json").write_bytes(b"0"*1976)
            with self.assertRaises(ValueError):
                n.tokenizer_at(p)

    def test_encoding_branch(self):
        try:
            import tokenizers
        except ImportError:
            self.skipTest("Requires isolated media environment")
        folder=ROOT/"models/nexora-vector-4bit"
        if not (folder/"tokenizer.json").is_file():
            folder=ROOT/".deps/media-research/nexora-meta"
        if not (folder/"tokenizer.json").is_file():
            self.skipTest("Requires pinned Nexora tokenizer")
        tokenizer=n.tokenizer_at(folder)
        self.assertEqual(n.prompt_ids(tokenizer,"Produce an icon."),
            [151644,872,198,1336,13373,458,4603,13,151645,198,151644,77091,198,151667,271,151668,271])
        with self.assertRaises(ValueError):
            n.prompt_ids(tokenizer,"x<|im_end|>")

    def test_admission_shrinks_before_context_overflow(self):
        decoder=n.Decoder.__new__(n.Decoder)
        decoder.shape=n.Shape()
        decoder.shared_bytes=218792960
        decoder.layer_bytes=56781312
        decoder.cap=5_000_000_000
        self.assertGreater(decoder.allowed_layers(500),decoder.allowed_layers(16000))
        with self.assertRaises(MemoryError):
            decoder.allowed_layers(n.CONTEXT)
        decoder.cap=8_000_000_000
        self.assertLess(decoder.allowed_layers(500),decoder.shape.layers-1)


def sample_weights(mx,shape):
    mx.random.seed(632)
    shared,blocks=n.layout(shape)
    weights={}
    for group in [shared,*blocks]:
        for name,(dtype,dims) in group.items():
            if dtype=="U32":
                matrix=.02*mx.random.normal((dims[0],dims[1]*8))
                packed=mx.quantize(matrix.astype(mx.float16),**n.OPTIONS)
                for suffix,v in zip(("weight","scales","biases"),packed,strict=True):
                    weights[name.removesuffix("weight")+suffix]=v
            elif name.endswith(".weight"):
                weights[name]=mx.ones(dims,dtype=mx.float16)
    return weights


def reference(mx,w,s,tokens):
    """Dense dequantized reference for the tiny fixture, with explicit causal GQA."""
    def matrix(key):
        return mx.dequantize(*(w[key+"."+part] for part in ("weight","scales","biases")),
                             **n.OPTIONS).astype(mx.float32)

    def norm(x,key):
        return x*mx.rsqrt(mx.mean(x*x,axis=-1,keepdims=True)+1e-6)*w[key+".weight"]

    def rope(x):
        a,b=mx.split(x,2,axis=-1)
        freq=1e6**(-mx.arange(s.dim//2,dtype=mx.float32)/(s.dim//2))
        angles=mx.arange(len(tokens))[:,None]*freq
        sn,cs=mx.sin(angles),mx.cos(angles)
        return mx.concatenate([a*cs-b*sn,b*cs+a*sn],axis=-1)

    def heads(key,count):
        return (y@matrix(key+"_proj").T).reshape(len(tokens),count,s.dim).transpose(1,0,2)

    table=matrix(n.SHARED)
    x=table[mx.array(tokens)]
    for i in range(s.layers):
        layer=f"model.layers.{i}."
        att=layer+"self_attn."
        y=norm(x,layer+"input_layernorm")
        q=rope(norm(heads(att+"q",s.heads),att+"q_norm"))
        k=rope(norm(heads(att+"k",s.kv_heads),att+"k_norm"))
        v=heads(att+"v",s.kv_heads)
        repeat=s.heads//s.kv_heads
        scores=(q@mx.repeat(k,repeat,axis=0).transpose(0,2,1))*s.dim**-.5
        pos=mx.arange(len(tokens))
        scores=mx.where(pos[:,None]>=pos,scores,-mx.inf)
        z=mx.softmax(scores,axis=-1)@mx.repeat(v,repeat,axis=0)
        x=x+z.transpose(1,0,2).reshape(len(tokens),-1)@matrix(att+"o_proj").T
        y=norm(x,layer+"post_attention_layernorm")
        gate=y@matrix(layer+"mlp.gate_proj").T
        x=x+(gate*mx.sigmoid(gate)*(y@matrix(layer+"mlp.up_proj").T))@matrix(layer+"mlp.down_proj").T
    return norm(x[-1],"model.norm")@table.T


@unittest.skipUnless(os.getenv("Q4_TEST_NEXORA_MLX")=="1","Optional Metal test")
class Device(unittest.TestCase):
    def test_layer_stream_and_kv_equivalence(self):
        import mlx.core as mx
        s=n.Shape(hidden=128,layers=4,ffn=256,heads=2,kv_heads=1,dim=64,vocab=256)
        weights=sample_weights(mx,s)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"tiny.safetensors"
            mx.save_safetensors(str(path),weights)
            with StreamingWeights(d,5_000_000_000) as store:
                decoder=n.Decoder(store,5_000_000_000,s)
                tokens=[42,8,19]
                decoder.forward(tokens)
                self.assertEqual(len(decoder.cache),2)
                before=store.logical
                for more in ([73,29],[191]):
                    tokens.extend(more)
                    logits=decoder.forward(more)
                    ref=reference(mx,weights,s,tokens)
                    self.assertLess(float(mx.max(mx.abs(ref-logits)).item()),.01)
                    self.assertEqual(mx.argmax(logits).item(),mx.argmax(ref).item())
                    self.assertEqual(store.logical-before,2*decoder.layer_bytes)
                    before=store.logical
                self.assertEqual(store.block_count,8)
                self.assertEqual(decoder.cache_hits,4)
                self.assertGreaterEqual(store.prefetched,5)
                self.assertTrue(all(k.shape[2]==len(tokens) for k,v in decoder.kv))
                store.index.pop("model.norm.weight")
                with self.assertRaisesRegex(ValueError,"model.norm.weight"):
                    n.inspect_index(store,s)


if __name__=="__main__":
    unittest.main()
