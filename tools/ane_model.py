"""Export one shared expert or dense QKV gate for the Core ML placement test."""
from pathlib import Path
import argparse
import sys
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from download import FILES
from header import header

ROOT=Path(__file__).resolve().parents[1]
CHECKPOINT=ROOT/'models'/FILES[0][0]


def weights(qkv=False):
    with CHECKPOINT.open('rb') as f:
        _,tensors,base=header(f)
        if qkv:
            sys.path.insert(0,str(ROOT/'.deps/llama.cpp-b13098/gguf-py'))
            from gguf.quants import dequantize
            from gguf.constants import GGMLQuantizationType
            shape,fmt,offset=tensors['blk.0.attn_qkv_gate.weight']
            if shape!=[2048,12288] or fmt!=GGMLQuantizationType.Q4_K:
                raise ValueError('expected the pinned Q4_K QKV gate')
            f.seek(base+offset)
            packed=np.fromfile(f,dtype=np.uint8,count=12288*8*144).reshape(12288,-1)
            return (dequantize(packed,GGMLQuantizationType.Q4_K),)
        def load(name,rows,cols):
            shape,fmt,offset=tensors['blk.0.ffn_'+name+'_shexp.weight']
            f.seek(base+offset)
            if fmt==0 and shape==[cols] and rows==1:
                return np.fromfile(f,dtype='<f4',count=cols).reshape(1,cols)
            if fmt!=8 or shape!=[cols,rows]:
                raise ValueError('expected ggml Q8_0')
            block=np.dtype([('d','<f2'),('q','i1',(32,))])
            data=np.fromfile(f,dtype=block,count=rows*cols//32)
            return (data['d'].astype(np.float32)[:,None]*data['q']).reshape(rows,cols)
        return (load('gate',512,2048),load('up',512,2048),
                load('down',2048,512),load('gate_inp',1,2048))


def export(n,weights,dest):
    x0=np.random.default_rng(447).normal(0,.25,(2048,n)).astype(np.float32)
    def sigmoid(v):
        return 1/(1+np.exp(-v))
    if len(weights)==1:
        reference=weights[0]@x0
    else:
        gate,up,down,router=weights
        g=gate@x0
        reference=(down@((g*sigmoid(g))*(up@x0)))*sigmoid(router@x0)
    x0.tofile(dest/'input.f32')
    reference.tofile(dest/'reference.f32')
    @mb.program(input_specs=[mb.TensorSpec(shape=(1,2048,1,n))],opset_version=ct.target.macOS15)
    def graph(x):
        def project(v,w):
            return mb.conv(x=v,weight=w[:,:,None,None])
        if len(weights)==1:
            return project(x,weights[0])
        hidden=mb.mul(x=mb.silu(x=project(x,gate)),y=project(x,up))
        scale=mb.sigmoid(x=project(x,router))
        return mb.mul(x=project(hidden,down),y=scale,name='result')
    model=ct.convert(graph,source='milinternal',convert_to='mlprogram',
                     compute_precision=ct.precision.FLOAT16,minimum_deployment_target=ct.target.macOS15,
                     skip_model_load=True)
    model.save(str(dest/'expert.mlpackage'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--qkv',action='store_true')
    args=parser.parse_args()
    out=args.out
    tensors=weights(args.qkv)
    for n in (1,32):
        directory=out/str(n)
        directory.mkdir(exist_ok=False,parents=True)
        export(n,tensors,directory)
