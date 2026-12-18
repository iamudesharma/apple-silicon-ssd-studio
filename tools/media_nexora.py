"""Optional Open4bits 4-bit Nexora Qwen3 decoder. No full checkpoint loading.

Forward pass adapted for an indexed layer stream from Apple MLX-LM v0.27.1
(mlx_lm/models/qwen3.py). MIT notice follows.

Copyright © 2023-2024 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

from media_stream import StreamingWeights


REVISION="fc6884bd224720025be1ba0b993af5ad86fe003b"
PINNED_FILES={
    "config.json":(1976,"fd32e51096ff3bf33d763748fcf8f52deb0eddc50ee1847e730761d1af3634cb"),
    "tokenizer.json":(11422840,"45c4ffda6666cf6d75d0b1f961f25964e2a52a62e78aaecb2f458e9ba9824112"),
}
OPTIONS=dict(bits=4,group_size=64,mode="affine")
SHARED="model.embed_tokens"
END=151645
CONTEXT=40960
CHUNK=256
MIB=1024**2


@dataclass(frozen=True)
class Shape:
    hidden:int=2560
    layers:int=36
    ffn:int=9728
    heads:int=32
    kv_heads:int=8
    dim:int=128
    vocab:int=151936

    @property
    def kv_per_token(self):
        # K and V in FP16, retained in all layers.
        return self.layers*self.kv_heads*self.dim*4


def tokenizer_at(directory):
    for name,(n,digest) in PINNED_FILES.items():
        path=directory/name
        if (path.is_symlink() or not path.is_file() or path.stat().st_size!=n or
                hashlib.sha256(path.read_bytes()).hexdigest()!=digest):
            raise ValueError(f"Wrong or missing Nexora {name}. Reinstall the pinned model.")
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(directory/"tokenizer.json"))
    if hasattr(tokenizer,"compile"):
        tokenizer.padding=tokenizer.truncation=None
        tokenizer=tokenizer.compile()
    else:
        tokenizer.no_padding()
        tokenizer.no_truncation()
    if tokenizer.token_to_id("<|im_end|>")!=END:
        raise ValueError("Mismatched Nexora control tokens")
    return tokenizer


def prompt_ids(tokenizer,text):
    # Exact single-user branch from this revision's chat_template.jinja.
    # add_generation_prompt=True, enable_thinking=False, no tools.
    if not text.strip() or any(mark in text for mark in ("<|","<think>","</think>")):
        raise ValueError("Expected a nonempty prompt without chat control tokens")
    chat=f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ids=tokenizer.encode(chat,add_special_tokens=False).ids
    if len(ids)>=CONTEXT:
        raise ValueError("Nexora input fills its 40,960 positions. Simplify the SVG or prompt.")
    return ids


def layout(shape):
    """Every tensor is accounted for. Only packed projection weights are accepted."""
    def matrix(name,rows,cols):
        return {name+".weight":("U32",(rows,cols//8)),
                name+".scales":("F16",(rows,cols//64)),
                name+".biases":("F16",(rows,cols//64))}
    h=shape.hidden
    shared=matrix(SHARED,shape.vocab,h)
    shared["model.norm.weight"]=("F16",(h,))
    row={"input_layernorm.weight":("F16",(h,)),
         "post_attention_layernorm.weight":("F16",(h,))}
    for name in ("q","k"):
        row[f"self_attn.{name}_norm.weight"]=("F16",(shape.dim,))
    for name,heads in (("q",shape.heads),("k",shape.kv_heads),("v",shape.kv_heads)):
        row.update(matrix(f"self_attn.{name}_proj",heads*shape.dim,h))
    row.update(matrix("self_attn.o_proj",h,shape.heads*shape.dim))
    for name in ("gate","up"):
        row.update(matrix(f"mlp.{name}_proj",shape.ffn,h))
    row.update(matrix("mlp.down_proj",h,shape.ffn))
    return shared,[{f"model.layers.{i}.{key}":value for key,value in row.items()}
                   for i in range(shape.layers)]


def inspect_index(store,shape):
    shared,blocks=layout(shape)
    seen=0
    for group in [shared,*blocks]:
        for key,expected in group.items():
            spec=store.index.get(key)
            if spec is None or (spec.dtype,spec.shape)!=expected:
                raise ValueError(f"Unexpected Nexora tensor {key}. Use the pinned MLX Q4 weights.")
            seen+=1
    if seen!=len(store.index):
        raise ValueError("Unexpected additional Nexora weights")
    return list(shared),[list(b) for b in blocks]


def _mm(mx,x,w,key):
    return mx.quantized_matmul(x,w[key+".weight"],w[key+".scales"],w[key+".biases"],
                               transpose=True,**OPTIONS)


def _layer(mx,x,w,prior,offset,shape):
    length=x.shape[1]

    def norm(a,name):
        return mx.fast.rms_norm(a,w[name+".weight"],1e-6)

    def attention(y,which,n):
        a=_mm(mx,y,w,"self_attn."+which+"_proj").reshape(1,length,n,shape.dim)
        if which=="v":
            return a.transpose(0,2,1,3)
        a=norm(a,"self_attn."+which+"_norm").transpose(0,2,1,3)
        return mx.fast.rope(a,shape.dim,traditional=False,base=1_000_000.,scale=1.,offset=offset)

    y=norm(x,"input_layernorm")
    q=attention(y,"q",shape.heads)
    k=attention(y,"k",shape.kv_heads)
    v=attention(y,"v",shape.kv_heads)
    if prior is not None:
        k=mx.concatenate([prior[0],k],axis=2)
        v=mx.concatenate([prior[1],v],axis=2)
    z=mx.fast.scaled_dot_product_attention(q,k,v,scale=shape.dim**-0.5,
                                            mask="causal" if length>1 else None)
    x=x+_mm(mx,z.transpose(0,2,1,3).reshape(1,length,-1),w,"self_attn.o_proj")
    y=norm(x,"post_attention_layernorm")
    gate=_mm(mx,y,w,"mlp.gate_proj")
    y=(gate*mx.sigmoid(gate))*_mm(mx,y,w,"mlp.up_proj")
    return x+_mm(mx,y,w,"mlp.down_proj"),(k,v)


class Decoder:
    def __init__(self,store,cap,shape=Shape()):
        import mlx.core as mx
        self.mx=mx
        self.shape=shape
        self.store=store
        shared,self.layers=inspect_index(store,shape)
        self.shared_bytes=sum(store.index[key].size for key in shared)
        self.layer_bytes=sum(store.index[key].size for key in self.layers[0])
        self.cap=cap
        self.offset=self.cache_hits=self.evictions=0
        self.cache=[]
        self.kv=[None]*shape.layers
        self.allowed_layers(CHUNK)
        # The tied input/output projection participates in every decode step.
        self.shared=store.load(shared)
        mx.eval(*self.shared.values())

    def allowed_layers(self,length):
        # Include staging, current layer, KV append, prefill activations, MLX
        # reuse pools, parser/worker overhead and margin for the supervisor.
        reserve=1536*MIB+4*self.layer_bytes
        spare=self.cap-reserve-self.shared_bytes-length*self.shape.kv_per_token
        if spare<0:
            raise MemoryError("Nexora KV would exceed the selected budget. Shorten the input or choose a larger profile.")
        # Keep a prefix hot between sweeps. A rolling LRU would miss every
        # layer on every token. Always stream a tail even with a large budget.
        hot=min(1_500_000_000,self.cap//3,spare)
        return max(0,min(self.shape.layers-2,hot//self.layer_bytes))

    def forward(self,ids):
        if not 0<len(ids)<=CHUNK or self.offset+len(ids)>CONTEXT:
            raise ValueError("Invalid Nexora chunk or context exceeded")
        mx=self.mx
        keep=self.allowed_layers(self.offset+len(ids))
        while len(self.cache)>keep:
            self.cache.pop()
            self.evictions+=1
        idx=mx.array([ids],dtype=mx.int32)
        x=mx.dequantize(*(self.shared[SHARED+"."+part][idx] for part in ("weight","scales","biases")),
                        **OPTIONS)
        cached=len(self.cache)
        self.cache_hits+=cached
        stream=self.store.blocks(self.layers[cached:])
        for i in range(self.shape.layers):
            if i<cached:
                w=self.cache[i]
            else:
                prefix=f"model.layers.{i}."
                w={k.removeprefix(prefix):v for k,v in next(stream).items()}
                if i<keep:
                    self.cache.append(w)
            x,self.kv[i]=_layer(mx,x,w,self.kv[i],self.offset,self.shape)
            # Retire the graph before dropping the current layer. Next layer
            # file reads run in the shared prefetcher during this evaluation.
            mx.eval(x,*self.kv[i])
            del w
        stream.close()
        self.offset+=len(ids)
        last=mx.fast.rms_norm(x[:,-1:,:],self.shared["model.norm.weight"],1e-6)
        return _mm(mx,last,self.shared,SHARED)[0,0]


def generate(prompt,model_dir,budget_bytes,progress):
    """Run a single greedy completion. The caller validates and renders the SVG."""
    import mlx.core as mx
    start=time.perf_counter()
    directory=Path(model_dir)
    if (directory/"model.safetensors").stat().st_size!=2263021878:
        raise ValueError("Wrong Nexora checkpoint size")
    tokenizer=tokenizer_at(directory)
    ids=prompt_ids(tokenizer,prompt)
    mx.set_cache_limit(128*MIB)
    mx.set_memory_limit(budget_bytes-1024*MIB)
    mx.reset_peak_memory()
    progress(.07,"Nexora · checking packed tensors")
    with StreamingWeights(directory,budget_bytes) as store:
        decoder=Decoder(store,budget_bytes)
        decoder.allowed_layers(len(ids))
        load_s=time.perf_counter()-start
        for begin in range(0,len(ids),CHUNK):
            progress(.10+.14*begin/len(ids),f"Nexora · prefill {begin}/{len(ids)} tokens")
            logits=decoder.forward(ids[begin:begin+CHUNK])
        generated=[]
        first=None
        while True:
            token=int(mx.argmax(logits).item())
            if first is None:
                first=time.perf_counter()-start
            if token==END:
                stop="eos"
                break
            if token>=tokenizer.get_vocab_size():
                raise ValueError("Nexora emitted an undefined vocabulary ID")
            generated.append(token)
            if "</svg>" in tokenizer.decode(generated[-10:],skip_special_tokens=False):
                text=tokenizer.decode(generated,skip_special_tokens=False).strip()
                if text.startswith("<svg") and text.endswith("</svg>"):
                    stop="svg_close"
                    break
            if decoder.offset>=CONTEXT:
                raise ValueError("Nexora reached its context limit before a complete SVG")
            if len(generated)==1 or len(generated)%8==0:
                progress(.25,f"Nexora · generated {len(generated)} tokens")
            logits=decoder.forward([token])
        result=tokenizer.decode(generated,skip_special_tokens=False)
        elapsed=time.perf_counter()-start
        metadata=dict(model="Open4bits/nexora-vector-v0.1-mlx-4Bit",revision=REVISION,
                      precision="affine-4bit-g64",sampling="greedy",stop=stop,
                      context=CONTEXT,prompt_tokens=len(ids),generated_tokens=len(generated),
                      load_s=load_s,ttft_s=first,elapsed_s=elapsed,
                      hot_layers=len(decoder.cache),layer_cache_hits=decoder.cache_hits,
                      layer_evictions=decoder.evictions,retained_layer_bytes=len(decoder.cache)*decoder.layer_bytes,
                      tied_projection_and_norm_bytes=decoder.shared_bytes,
                      kv_bytes=decoder.offset*decoder.shape.kv_per_token,
                      mlx_peak_bytes=mx.get_peak_memory(),stream=store.stats())
        del decoder,logits
    mx.clear_cache()
    return result,metadata
