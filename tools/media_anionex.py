"""Offline streaming adapter for Anionex 49e840c and its native MLX Q8 pin.

Uses the pinned UnlimitedSVG, GlobalAttention, OfficialMoE and GreedyHead
(MIT, 2026 Anionex and Baidu, see .deps/media-research/anionex/LICENSE).
Only the isolated worker imports MLX. No checkpoint conversion or mmap.
"""
from collections import OrderedDict
import gc
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from media_guard import ANIONEX_ID as ID
from media_stream import StreamingWeights, unique

ROOT = Path(__file__).resolve().parents[1]
REV = '49e840cae7d9c8f3538c8dd3774fc13609c0122b'
SRC = ROOT/'.deps/media-research/anionex'
PYTHON = ROOT/'.deps/anionex-env/bin/python'
MODEL = ROOT/'models/anionex-unlimited-q8'
PIN = json.loads(Path(__file__).with_name('anionex-checkpoint.json').read_text())

MIB = 1024**2
# Fixed 2048-square encoder, chunked head setup, one routed prefill layer,
# growing KV and a separate CPU reserve for read slots, cache and interpreter.
MLX_LIMIT = 2_100_000_000
# Six 3,655,680-byte expert rows × eleven layers per decode step. An LRU
# shorter than one pass cycles out hot rows before the next token uses them.
CACHE_BYTES = 512*MIB
CPU_RESERVE = 1_300_000_000
ADMISSION = (MLX_LIMIT + CPU_RESERVE + MIB-1)//MIB + 768
LANG = 'language_model.model.'
PARTS = ('weight','scales','biases')


def check_pair():
    from media_download import check_install
    if not PYTHON.exists() or not (SRC/'.git').exists():
        raise ValueError('Anionex SSD requires its separate pinned runner and Python environment')
    rev = subprocess.check_output(['git','-C',str(SRC),'rev-parse','HEAD'],text=True).strip()
    pair = json.loads((SRC/'src/unlimited_svg_mlx/checkpoints.json').read_text())['q8']['huggingface']
    if rev != REV or pair != {k:PIN[k] for k in ('revision','repo')}:
        raise ValueError('Incorrect runner or Q8 revision')
    if subprocess.check_output(['git','-C',str(SRC),'status','--porcelain','--','src']):
        raise ValueError('Modified Anionex source')
    try:
        check_install(MODEL,PIN)
    except ValueError as error:
        raise ValueError('Incomplete Anionex Q8 checkpoint. Verify the pinned files.') from error


class RowCache:
    """One reader, one worker, packed bytes only. Never pin a whole span via a view."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = OrderedDict()
        self.size = self.peak = self.hits = self.misses = self.evictions = self.saved = 0

    def copy_into(self, key, i, dest):
        item = (key,i)
        raw = self.data.get(item)
        if raw is None:
            self.misses += 1
            return False
        self.data.move_to_end(item)
        dest[:] = raw
        self.hits += 1
        self.saved += len(raw)
        return True

    def save(self,key,i,src):
        if len(src)>self.capacity:
            return
        while self.size+len(src)>self.capacity:
            self.size -= len(self.data.popitem(last=False)[1])
            self.evictions += 1
        self.data[key,i] = bytes(src)
        self.size += len(src)
        self.peak = max(self.peak,self.size)

    def stats(self):
        return dict(capacity_bytes=self.capacity, peak_bytes=self.peak, row_hits=self.hits,
                    row_misses=self.misses, evictions=self.evictions, bytes_avoided=self.saved)


def layout(reader, root):
    config = json.loads((root/'config.json').read_text())
    if config.get('unlimited_svg_mlx',{}).get('precision')!='q8' or \
            config['unlimited_svg_mlx'].get('format_version')!=1:
        raise ValueError('Expected the pinned native Anionex Q8 format')
    index = json.loads((root/'model.safetensors.index.json').read_text(),object_pairs_hook=unique)['weight_map']
    files = dict(zip(reader.fds,sorted(root.rglob('*.safetensors'))))
    if set(index)!=set(reader.keys()) or any(index[k]!=files[x.fd].name for k,x in reader.index.items()):
        raise ValueError('Anionex shard inventory does not match its index')
    for key,x in reader.index.items():
        expected = 'U32' if key.endswith('.weight') and key[:-6]+'scales' in index else 'BF16'
        if x.dtype!=expected:
            raise ValueError(f'Unexpected tensor dtype for {key}')
    return config


def _replace(module, prefix, tensors):
    module.load_weights([(key[len(prefix):], value) for key,value in tensors.items()],strict=False)


def _detach(module, keys):
    import mlx.core as mx
    module.load_weights([(key,mx.zeros((0,),dtype=mx.uint8)) for key in keys],strict=False)


class VisionBlocks:
    """Run the original SAM / CLIP loops with at most one prefetched successor."""
    def __init__(self, reader, layers, prefix, progress, start, stop):
        self.reader,self.layers,self.prefix = reader,layers,prefix
        self.progress,self.start,self.stop = progress,start,stop

    def __iter__(self):
        import mlx.core as mx
        prefixes = [f'{self.prefix}{i}.' for i in range(len(self.layers))]
        groups = [[k for k in self.reader.keys() if k.startswith(prefix)] for prefix in prefixes]
        for i,weights in enumerate(self.reader.blocks(groups)):
            block = self.layers[i]
            prefix = prefixes[i]
            _replace(block,prefix,weights)
            del weights
            def run(x,**kw):
                result=block(x,**kw)
                mx.eval(result)
                mx.synchronize()
                return result
            try:
                yield run
            finally:
                _detach(block,[k[len(prefix):] for k in groups[i]])
            name='SAM' if self.prefix.startswith('sam') else 'CLIP'
            self.progress(self.start+(self.stop-self.start)*(i+1)/len(groups),
                          f'{name} block {i+1}/{len(groups)}')


def compact_routes(ids):
    """Return sorted disk rows and the original route order in the compact table."""
    rows=sorted(set(ids))
    mapping={r:i for i,r in enumerate(rows)}
    return rows,[mapping[r] for r in ids]


class ExpertRows:
    """Keep the official router/reduction, replacing only its SwitchGLU weight store."""
    def __init__(self, reader, module, prefix, cache, counters):
        self.reader,self.module,self.prefix = reader,module,prefix
        self.cache,self.counters = cache,counters
        self.keys=[k for k in reader.keys() if k.startswith(prefix)]
        self.local=[k[len(prefix):] for k in self.keys]
        if len(self.keys)!=9 or any(reader.index[k].shape[0]!=64 for k in self.keys):
            raise ValueError('Invalid Q8 routed expert layout')

    def __call__(self,x,indices):
        import mlx.core as mx
        ids=indices.reshape(-1).tolist()
        rows,local=compact_routes(ids)
        if len(rows)==64:
            # The image prefix can route to all experts. Retain only this layer.
            selected=self.reader.load(self.keys)
            self.counters['full_layer_reads']+=1
        else:
            selected={k:self.reader.rows(k,rows,cache=self.cache if indices.size==6 else None)
                      for k in self.keys}
        _replace(self.module,self.prefix,selected)
        del selected
        self.counters['routed_calls']+=1
        self.counters['selected_rows']+=len(rows)
        self.counters['routed_slots']+=len(ids)
        try:
            remapped=mx.array(local,dtype=indices.dtype).reshape(indices.shape)
            y=self.module(x,remapped)
            mx.eval(y)
            mx.synchronize()
            return y
        finally:
            _detach(self.module,self.local)


class Embeddings:
    def __init__(self,reader):
        self.reader=reader

    def __call__(self,ids):
        import mlx.core as mx
        rows = ids.reshape(-1).tolist()
        tensors = [self.reader.rows(LANG+'embed_tokens.'+k,rows) for k in PARTS]
        return mx.dequantize(*tensors,group_size=64,bits=8,mode='affine').reshape(*ids.shape,1280)


def screened(head,chunk=4096):
    """Build Anionex's per-row screening tables in stripes. Keep original Q8 for rescore."""
    import mlx.core as mx
    from unlimited_svg_mlx.head import GreedyHead
    parts=[]
    size=head.weight.shape[0]
    for i in range(0,size,chunk):
        tile=SimpleNamespace(**{k:getattr(head,k)[i:i+chunk] for k in PARTS})
        piece=GreedyHead(tile,True)
        parts.append((*piece.packed,piece.errors))
    # Reuse the original scorer and Metal kernels, with complete row tables.
    piece.vocab_size=size
    piece.original=[getattr(head,k) for k in PARTS]
    *packed,piece.errors=[mx.concatenate(column,axis=0) for column in zip(*parts)]
    piece.packed=tuple(packed)
    mx.eval(piece.packed,piece.errors)
    return piece


def _check_peak(mx):
    if mx.get_peak_memory()>MLX_LIMIT:
        raise MemoryError('Streamed Anionex crossed its MLX working-set reserve')


def _build(reader,root,folder,progress,details):
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten
    from unlimited_svg_mlx.model import (UnlimitedSVG, Model, ModelConfig, GlobalAttention,
                                          DeepseekV2MoE, OfficialMoE, Tokenizer)
    from unlimited_svg_mlx.weights import quantize

    def checkpoint(stage):
        mx.synchronize()
        gc.collect()
        mx.clear_cache()
        details['stages'][stage]=dict(logical_bytes=reader.logical,active_bytes=mx.get_active_memory(),
                                      peak_bytes=mx.get_peak_memory())
        _check_peak(mx)

    class Streamed(UnlimitedSVG):
        def __init__(self):
            cfg=ModelConfig.from_dict(layout(reader,root))
            cfg.vision_config.layer_norm_eps=1e-5
            net=Model(cfg)
            quantize(net)
            net.eval()
            # Never evaluate initializers. Keep module shapes, discard lazy random weights.
            shapes={k:v.shape for k,v in tree_flatten(net.parameters())}
            if shapes!={k:v.shape for k,v in reader.index.items()}:
                bad=[k for k in shapes.keys()|reader.keys() if shapes.get(k)!=getattr(reader.index.get(k),'shape',None)]
                raise ValueError(f'Unexpected Anionex model shapes: {bad[:3]}')
            _detach(net,shapes)
            self.model=net
            for block in net.sam_model.blocks:
                if block.window_size==0:
                    block.attn.__class__=GlobalAttention
            sam,clip='sam_model.blocks.','vision_model.transformer.layers.'
            fixed=[k for k in reader.keys() if not k.startswith((sam,clip,'language_model.'))]
            _replace(net,'',reader.load(fixed))
            net.sam_model.blocks=VisionBlocks(reader,net.sam_model.blocks,sam,progress,.20,.42)
            trans=net.vision_model.transformer
            trans.layers=VisionBlocks(reader,trans.layers,clip,progress,.42,.56)
            net.language_model.model.embed_tokens=Embeddings(reader)
            self.tokenizer=Tokenizer.from_file(str(root/'tokenizer.json'))
            self.eos=self.tokenizer.token_to_id('<｜end▁of▁sentence｜>')
            if self.tokenizer.token_to_id('<image>')!=128815 or self.eos!=1:
                raise ValueError('Unexpected Anionex tokenizer')
            self.ids=[0]+[128815]*(32*33+1)+self.tokenizer.encode(' SVG:',add_special_tokens=False).ids
            self.input_ids=mx.array([self.ids])
            self.cached_key=self.cached_embeds=self.last_saved_path=None
            self.archive_dir=folder/'private-archive'
            checkpoint('prepared')

        def _embed(self,canvas):
            t=time.monotonic()
            result=super()._embed(canvas)
            net=self.model
            for name in ('sam_model','vision_model','projector','image_newline','view_separator'):
                del net[name]
            checkpoint('vision_released')
            details['vision_s']=time.monotonic()-t
            details['embedding_sha256']=hashlib.sha256(np.asarray(result.view(mx.uint16)).tobytes()).hexdigest()
            t=time.monotonic()
            progress(.58,'Preparing Q8 decoder and vocabulary')
            dense=[k for k in reader.keys() if k.startswith('language_model.')
                   and '.switch_mlp.' not in k and '.embed_tokens.' not in k]
            _replace(net,'',reader.load(dense))
            moe_count=0
            for i,layer in enumerate(net.layers):
                if isinstance(layer.mlp,DeepseekV2MoE):
                    layer.mlp.__class__=OfficialMoE
                    layer.mlp.gate.weight=layer.mlp.gate.weight.astype(mx.float32)
                    layer.mlp.switch_mlp=ExpertRows(reader,layer.mlp.switch_mlp,
                        f'{LANG}layers.{i}.mlp.switch_mlp.',self.rows,details['experts'])
                    moe_count+=1
            if moe_count!=11:
                raise ValueError('Unexpected Anionex MoE depth')
            self.greedy_head=screened(net.language_model.lm_head)
            checkpoint('decoder_ready')
            details['decoder_setup_s']=time.monotonic()-t
            progress(.61,'Prefilling the image prefix')
            return result

    runner=Streamed()
    runner.rows=RowCache(CACHE_BYTES)
    return runner


def generate(root,folder,image,budget,progress,update,details):
    import mlx.core as mx
    if not 5*10**9<=budget<=8*10**9 or MLX_LIMIT+CPU_RESERVE>budget:
        raise MemoryError('Invalid streamed Anionex worker budget')
    mx.set_memory_limit(min(mx.get_memory_limit(),MLX_LIMIT))
    def monitored_update(row):
        # Enforce the MLX reserve during long KV growth as well as at stage boundaries.
        _check_peak(mx)
        update(row)

    details.update(streaming=True,stages={},experts=dict(full_layer_reads=0,routed_calls=0,
                                                       selected_rows=0,routed_slots=0))
    with StreamingWeights(root,budget) as reader:
        t=time.monotonic()
        model=_build(reader,root,folder,progress,details)
        details.update(load_s=time.monotonic()-t,mlx_loaded_bytes=mx.get_active_memory())
        progress(.18,'Encoding reference image')
        t=time.monotonic()
        try:
            result=model.generate(image,temperature=0.0,seed=42,progress=monitored_update)
            mx.synchronize()
            _check_peak(mx)
            return result
        finally:
            details.update(stream=reader.stats(),cache=model.rows.stats(),
                           generation_s=time.monotonic()-t,mlx_peak_bytes=mx.get_peak_memory())
            del model
            mx.synchronize()
            gc.collect()
            mx.clear_cache()
            details['active_after_release_bytes']=mx.get_active_memory()


def restore_canvas(source,image):
    """Undo a confirmed padded white input panel, never infer or redraw a shape.

    Only unmatte a single flat white underlay when the remaining geometry
    agrees with the uploaded alpha silhouette. Otherwise retain the native SVG.
    """
    from PIL import Image, ImageOps
    import numpy as np
    import media_svg as svg

    raw=svg._tree(source)
    original=svg._xml(raw)
    if len(raw)<2:
        return original,False
    width,height=map(int,(raw.get('width'),raw.get('height')))
    vx,vy,vw,vh=svg._numbers(raw.get('viewBox'))
    if width!=height or vw!=vh or vw<=0:
        return original,False
    # Use the pinned preprocessing geometry, including the model's integer rounding.
    image=ImageOps.exif_transpose(image)
    w,h=image.size
    alpha=image.convert('RGBA').getchannel('A')
    if alpha.getextrema()!=(0,255) or max(alpha.getpixel((x,y))
            for x in (0,w-1) for y in (0,h-1))!=0:
        return original,False
    scale=2048/max(w,h)
    fitted=[max(1,round(i*scale)) for i in (w,h)]
    x,y=[round((2048-i)/2) for i in fitted]
    # A square viewport with no paint outside the known content rectangle.
    # A small raster check is used only for eligibility. Delivered paths stay intact.
    side=512
    expected=(round(x/4),round(y/4),round((x+fitted[0])/4),round((y+fitted[1])/4))
    if min(fitted)<64:
        return original,False
    group=raw[0]
    leaf=group[0] if group.tag=='g' and len(group)==1 else group
    if leaf.tag not in ('rect','path') or leaf.get('fill',group.get('fill','')).lower() not in (
            'white','#fff','#ffffff'):
        return original,False
    raw.set('width',str(side))
    raw.set('height',str(side))
    panel=svg.ET.Element('svg',raw.attrib)
    panel.append(group)
    def render(node):
        with Image.open(BytesIO(svg.preview(svg._xml(node)))) as im:
            return im.convert('RGBA')
    try:
        underlay=render(panel)
        if underlay.getbbox()!=expected or any(lo!=255 for lo,_ in underlay.crop(expected).getextrema()):
            return original,False
        raw.remove(group)
        foreground=render(raw).getchannel('A')
    except ValueError:
        return original,False
    box=foreground.getbbox()
    if not box or box[0]<expected[0] or box[1]<expected[1] or box[2]>expected[2] or box[3]>expected[3]:
        return original,False
    paint=foreground.crop(expected)
    candidate=np.asarray(paint)>=128
    reference=np.asarray(alpha.resize(paint.size,Image.Resampling.LANCZOS))>=128
    if (candidate & reference).sum() < .90*max(1,(candidate | reference).sum()):
        return original,False
    u=vw/2048
    raw.set('viewBox',' '.join(f'{n:.12g}' for n in (vx+x*u,vy+y*u,fitted[0]*u,fitted[1]*u)))
    return svg.finalize(svg._xml(raw),dict(width=w,height=h)),True


def vectorize(raster,folder,budget,progress):
    """Studio's explicit opt-in path. Uses the isolated interpreter and job scratch."""
    from PIL import Image
    import media_svg as svg

    for k in ('XDG_DATA_HOME','HF_HOME','XDG_CACHE_HOME','MPLCONFIGDIR'):
        os.environ[k]=str(folder/k)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
                      DO_NOT_TRACK='1',HF_DATASETS_OFFLINE='1')
    with Image.open(BytesIO(raster),formats=['PNG','JPEG','WEBP','BMP']) as image:
        if image.width*image.height>svg.MAX_RASTER or getattr(image,'is_animated',False):
            raise ValueError('Choose a single still image up to 12 megapixels')
        progress(.06,'Loading isolated MLX runtime')
        t=time.monotonic()
        sys.path.insert(0,str(SRC/'src'))
        import mlx.core as mx
        mx.set_cache_limit(32*MIB)
        mx.set_memory_limit(min(mx.get_memory_limit(),MLX_LIMIT))
        mx.reset_peak_memory()
        from unlimited_svg_mlx import UnlimitedSVG  # Import the pinned dependencies before timing load.
        details=dict(model=ID,runner=REV,revision=PIN['revision'],import_s=time.monotonic()-t)
        def update(row):
            details.update(tokens=row['tokens'],ttft_s=row['ttft'],decode_tps=row['tokens_per_second'])
            progress(.65,f"Decoding token {row['tokens']}")
        progress(.15,'Indexing native Q8 weights')
        raw=generate(MODEL,folder,image,budget,progress,update,details)
        progress(.87,'Validating generated canvas')
        source=svg.validate(raw)
        details['native_svg_sha256']=hashlib.sha256(source.encode()).hexdigest()
        source,details['canvas_restored']=restore_canvas(source,image)
        return source,details
