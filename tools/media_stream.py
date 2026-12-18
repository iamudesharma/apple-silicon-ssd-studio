"""Indexed, bounded safetensors reads. Only the inference thread touches MLX.

The worker owns a read-only descriptor per shard. F_NOCACHE follows the GGUF
reader in src/engine.cpp. One background reader prepares only the next block.
There are no mappings, full-checkpoint deserializers or hidden lazy disk reads.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import fcntl
from itertools import islice
import json
import math
import os
import stat
import sys
import time

DTYPES = {'F32':('f4',4),'F16':('f2',2),'BF16':('u2',2),'U32':('u4',4),
          'I32':('i4',4),'I64':('i8',8),'U8':('u1',1),'I8':('i1',1)}


@dataclass(frozen=True)
class Tensor:
    fd:int
    offset:int
    size:int
    shape:tuple
    dtype:str


def unique(pairs):
    d=dict(pairs)
    if len(d)!=len(pairs):
        raise ValueError('Duplicate fields in safetensors header')
    return d


def readinto(fd, dest, start):
    buf=memoryview(dest).cast('B')
    while buf:
        n=os.preadv(fd,[buf[:8*1024**2]],start)
        if not n:
            raise EOFError('Short tensor read')
        start+=n
        buf=buf[n:]


class StreamingWeights:
    def __init__(self, directory, budget_bytes):
        self.directory=Path(directory)
        self.cap=min(512*1024**2,budget_bytes//6)
        self.index={}
        self.fds=[]
        self.reader=None
        self.logical=self.calls=self.block_count=self.prefetched=self.max_group=0
        self.read_s=self.wait_s=0.

    def __enter__(self):
        try:
            for path in sorted(self.directory.rglob('*.safetensors')):
                self._open(path)
            if not self.index:
                raise ValueError(f'Missing weights under {self.directory}')
            self.reader=ThreadPoolExecutor(1,thread_name_prefix='media-pread')
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self,*args):
        if self.reader:
            self.reader.shutdown(wait=True,cancel_futures=True)
            self.reader=None
        for fd in self.fds:
            os.close(fd)
        self.fds.clear()
        self.index.clear()

    def _open(self,path):
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        self.fds.append(fd)
        info=os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size<10:
            raise ValueError('Invalid weight file')
        if sys.platform=='darwin':
            fcntl.fcntl(fd,fcntl.F_NOCACHE,1)
            fcntl.fcntl(fd,getattr(fcntl,'F_RDAHEAD',45),0)
        n=int.from_bytes(os.pread(fd,8,0),'little')
        if not 2<=n<=min(16*1024**2,info.st_size-8):
            raise ValueError('Bad safetensors header length')
        raw=bytearray(n)
        readinto(fd,raw,8)
        h=json.loads(raw,object_pairs_hook=unique)
        if not isinstance(h,dict):
            raise ValueError('Expected safetensors object header')
        h.pop('__metadata__',None)
        for item in h.values():
            if (not isinstance(item,dict) or not isinstance(item.get('shape'),list)
                    or not isinstance(item.get('dtype'),str)
                    or not isinstance(item.get('data_offsets'),list)
                    or len(item['data_offsets'])!=2
                    or any(type(n)!=int for n in item['data_offsets'])):
                raise ValueError('Invalid safetensors descriptor')
        prev=0
        for key,item in sorted(h.items(),key=lambda pair:pair[1]['data_offsets'][0]):
            a,b=item['data_offsets']
            dtype=item['dtype']
            shape=tuple(item['shape'])
            if (key in self.index or not key or dtype not in DTYPES
                    or type(a)!=int or type(b)!=int or a!=prev or not a<b<=info.st_size-8-n
                    or any(type(x)!=int or x<=0 for x in shape)
                    or math.prod(shape)*DTYPES[dtype][1]!=b-a):
                raise ValueError(f'Invalid tensor span for {key}')
            self.index[key]=Tensor(fd,8+n+a,b-a,shape,dtype)
            prev=b
        if prev+8+n!=info.st_size:
            raise ValueError('Incomplete safetensors index')

    def keys(self):
        return self.index.keys()

    def _plan(self,keys):
        tensors={name:self.index[name] for name in keys}
        n=sum(x.size for x in tensors.values())
        if not n or n>self.cap:
            raise ValueError(f'Tensor group needs {n} bytes, staging limit {self.cap}. Split the group.')
        self.max_group=max(n,self.max_group)
        return sorted(tensors.items(),key=lambda pair:(pair[1].fd,pair[1].offset))

    def _raw(self,plan):
        # Coalesce exactly adjacent requested spans, never unrelated layers.
        t=time.perf_counter()
        data={}
        i=0
        while i<len(plan):
            start=i
            x=plan[i][1]
            end=x.offset+x.size
            i+=1
            while i<len(plan) and plan[i][1].fd==x.fd and plan[i][1].offset==end:
                end+=plan[i][1].size
                i+=1
            buf=bytearray(end-x.offset)
            readinto(x.fd,buf,x.offset)
            self.logical+=len(buf)
            self.calls+=1
            for key,z in plan[start:i]:
                data[key]=(z,memoryview(buf)[z.offset-x.offset:z.offset-x.offset+z.size])
        self.read_s+=time.perf_counter()-t
        return data

    @staticmethod
    def _array(spec,raw,shape=None):
        import mlx.core as mx
        import numpy as np
        a=mx.array(np.frombuffer(raw,dtype=DTYPES[spec.dtype][0]).reshape(spec.shape if shape is None else shape))
        return a.view(mx.bfloat16) if spec.dtype=='BF16' else a

    def _convert(self,raw):
        return {k:self._array(spec,buf) for k,(spec,buf) in raw.items()}

    def load(self,keys):
        t=time.perf_counter()
        raw=self._raw(self._plan(keys))
        self.wait_s+=time.perf_counter()-t
        return self._convert(raw)

    def rows(self,key,indices,*,cache=None):
        spec=self.index[key]
        if not spec.shape:
            raise ValueError('A scalar has no embedding rows')
        width=spec.size//spec.shape[0]
        # Bound the Python row index and views as well as the tensor itself.
        limit=min(self.cap//width,self.cap//256 if self.cap>=65536 else self.cap)
        indices=list(islice(indices,limit+1))
        if (not indices or len(indices)>limit or
                any(type(i)!=int or not 0<=i<spec.shape[0] for i in indices)):
            raise ValueError('Invalid or oversized embedding row selection')
        start=time.perf_counter()
        buf=bytearray(len(indices)*width)
        seen={}
        view=memoryview(buf)
        for k,i in enumerate(indices):
            dst=view[k*width:(k+1)*width]
            if i in seen:
                dst[:]=seen[i]
            elif cache is not None and cache.copy_into(key,i,dst):
                seen[i]=dst
            else:
                readinto(spec.fd,dst,spec.offset+i*width)
                self.calls+=1
                self.logical+=width
                if cache is not None:
                    cache.save(key,i,dst)
                seen[i]=dst
        duration=time.perf_counter()-start
        self.wait_s+=duration
        self.read_s+=duration
        return self._array(spec,buf,(len(indices),*spec.shape[1:]))

    def blocks(self,groups):
        # Per-step eviction is explicit. Do not retain a future pointing at the
        # completed block during evaluation of its successor.
        it=iter(groups)
        keys=next(it,None)
        if keys is None:
            return
        future=self.reader.submit(self._raw,self._plan(keys))
        while future is not None:
            t=time.perf_counter()
            raw=future.result()
            self.wait_s+=time.perf_counter()-t
            future=None
            keys=next(it,None)
            if keys is not None:
                future=self.reader.submit(self._raw,self._plan(keys))
                self.prefetched+=1
            weights=self._convert(raw)
            del raw
            self.block_count+=1
            yield weights
            del weights

    def stats(self):
        return dict(logical_bytes=self.logical,read_spans=self.calls,read_s=self.read_s,
                    foreground_wait_s=self.wait_s,blocks=self.block_count,
                    prefetched_blocks=self.prefetched,max_group_bytes=self.max_group,
                    staging_cap_per_slot=self.cap,uncached=sys.platform=='darwin')
