"""Offline Wan 2.1 T2V on MLX. Invoke in the guarded, exclusive media worker.

Model modules, sampler and VAE from sarthakrawool/shuttrr (MIT, Sarthak
Rawool) at SHUTTRR_REV, including Blaizzy/mlx-video (MIT, Prince Canuma).
See LICENSE and shutter/families/wan/model/LICENSE.mlx-video in that checkout.
The adapter supplies explicit tensor reads and stage ownership. MLX and its
optional dependencies are deliberately imported only by the worker.
"""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

SHUTTRR_REV = '22a8b6c0a2577c2caa465790b948eb7c74da76d6'
SHUTTRR = Path(__file__).resolve().parents[1]/'.deps/media-research/shuttrr'
DEFAULTS = dict(width=320, height=192, frames=9, steps=12, fps=8, seed=42,
                guidance=5.0, sample_shift=5.0, negative_prompt='', vae_tile=False, export_frames=False,
                stream_projections=True)
Q8 = {'bits': 8, 'group_size': 64}
VARIANT = 'wan2.1-t2v-1.3b'
TILE = 256
GB = 10**9


def validate(params):
    """Reject incompatible requests rather than changing geometry or sampling."""
    p = {**DEFAULTS, **params}
    for k in ('width', 'height', 'frames', 'steps', 'seed'):
        if type(p[k]) is not int or p[k] < (0 if k == 'seed' else 1):
            raise ValueError(f'{k} must be a whole number, at least {0 if k == "seed" else 1}')
    if p['width'] % 16 or p['height'] % 16:
        raise ValueError('Wan width and height must be multiples of 16')
    if (p['frames'] - 1) % 4:
        raise ValueError('Wan needs 4n+1 frames, for example 17 or 33')
    if max(p['width']//16, p['height']//16, 1 + (p['frames']-1)//4) > 1024:
        raise ValueError('Dimensions exceed Wan’s 1024-position RoPE tables')
    if p['seed'] >= 2**64:
        raise ValueError('Seed must fit in 64 unsigned bits')
    for k in ('guidance', 'fps', 'sample_shift'):
        if type(p[k]) not in (int, float) or not (0 < p[k] <= 3.4028234e38):
            raise ValueError(f'{k} must be finite and positive')
    if p['guidance'] < 1:
        raise ValueError('Guidance must be at least 1. Choose 1 to disable guidance.')
    # UniPC needs distinct interior sigmas strictly between zero and one.
    # The first shifted sigma is 999*s/(1+999*s), rounded to float32.
    if 999*p['sample_shift'] >= 2**25-1 or p['sample_shift'] < 2**-126:
        raise ValueError('sample_shift is outside the stable range for the float32 scheduler')
    if any(type(p[k]) is not bool for k in ('vae_tile', 'export_frames','stream_projections')):
        raise ValueError('vae_tile and export_frames must be booleans')
    if not isinstance(p.get('prompt'), str) or not p['prompt'].strip():
        raise ValueError('A nonempty video prompt is required')
    if not isinstance(p['negative_prompt'], str):
        raise ValueError('Negative prompt must be a string')
    if p['negative_prompt'].strip() and p['guidance'] == 1:
        raise ValueError('A negative prompt requires guidance greater than 1')
    return p


def estimate_bytes(params, *, resident_control=False):
    """Admission model, not a measurement or replacement for the host watchdog.

    Adapted from Shuttrr's Wan stage_needs. Include the full 4-frame causal
    decoder working set at the requested (or explicitly tiled) size, model
    components, live tensors and headroom for the Python/Metal/MP4 processes.
    Sequential stage peaks do not overlap.
    """
    p = validate(params)
    width, height = p['width'], p['height']
    area = width * height
    latent_t = 1 + (p['frames'] - 1)//4
    tokens = area//256 * latent_t
    batch = 1 if p['guidance'] == 1 else 2
    latents = 16 * latent_t * (area//64) * 4
    # umT5: two Q8 read windows, one FP32 block, BF16 conversions, F32 attention.
    # Projection streaming holds at most two 44.6 MB packed windows, one
    # 168 MB FP32 product weight, its BF16 source and attention workspace.
    # Constrain the encoder MLX allocator to this envelope as well.
    encoder = PROJECTION_LIMIT if p['stream_projections'] else 2_200_000_000
    # BF16 projections, FP32 residuals/RoPE and feed-forward intermediates.
    work = tokens * (batch * (26*1536 + 3*8960) + 8*1536)
    weights = 1_535_000_000 if resident_control else 160_000_000
    denoise = weights + work + 6*latents + 32_000_000 + p['steps'] * 128
    # Tiled mode additionally retains the blended result and overlap weights.
    pixels = min(width, TILE)*min(height, TILE) if p['vae_tile'] else area
    blend = area*p['frames']*48 if p['vae_tile'] else 0
    # The original 27,648 bytes/pixel approximation underpredicted M1 Pro
    # allocations. Round up both the intercept and slope from the 192x112
    # and 320x192 MLX peaks, then reserve a separate GB for CPU/staging.
    # See results/media/{wan-e2e,wan-shore,wan-sunset}/report.json.
    decode = 565_000_000 + 2*latents + pixels*44_000 + blend + area*32
    return max(encoder, denoise, decode) + 1_000_000_000


def _manifest(root):
    data = json.loads((root/'shuttrr.json').read_text())
    cfg, parts = data['config'], data['parts']
    required = dict(model_type='t2v', model_version='2.1', dim=1536, ffn_dim=8960,
                    num_layers=30, num_heads=12, text_dim=4096, in_dim=16, out_dim=16,
                    vae_z_dim=16, vae_stride=[4, 8, 8], dual_model=False)
    if (data.get('variant') != VARIANT or data.get('format') != 1
            or any(cfg.get(k) != v for k, v in required.items())
            or parts['vae'].get('kind') != 'wan2.1' or parts['vae'].get('dtype') != 'F32'
            or any(parts[part].get('quant') != Q8 or parts[part].get('n_blocks') != n
                   for part, n in (('dit', 30), ('text_encoder', 24)))):
        raise ValueError('Expected Wan 2.1 T2V 1.3B LowMem with Q8 DiT and umT5')
    return cfg


def _groups(keys, n):
    groups, rest = [[] for _ in range(n)], []
    for key in keys:
        if not key.startswith('blocks.'):
            rest.append(key)
            continue
        _, idx, leaf = key.split('.', 2)
        if not idx.isdigit() or str(int(idx)) != idx or int(idx) >= n or not leaf:
            raise ValueError(f'Unexpected Wan block tensor {key}')
        groups[int(idx)].append(key)
    if not all(groups):
        raise ValueError('Wan checkpoint has missing blocks')
    return groups, rest


def _local(tensors, index):
    prefix = f'blocks.{index}.'
    if not tensors or any(not k.startswith(prefix) for k in tensors):
        raise ValueError(f'Expected only weights for Wan block {index}')
    return {k[len(prefix):]: v for k, v in tensors.items()}


def _tokenize(root, p):
    from tokenizers import Tokenizer
    from shutter.families.wan.pipeline import clean_text, NEG_PROMPT

    tokenizer = Tokenizer.from_file(str(root/'tokenizer/tokenizer.json'))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    if tokenizer.token_to_id('<pad>') != 0 or tokenizer.token_to_id('</s>') != 1:
        raise ValueError('Incorrect umT5 pad or end token')
    texts = [p['prompt']]
    if p['guidance'] > 1:
        texts.append(p['negative_prompt'] or NEG_PROMPT)
    result = []
    for text in texts:
        ids = tokenizer.encode(clean_text(text), add_special_tokens=True).ids
        if not ids or ids[-1] != 1:
            raise ValueError('Unexpected umT5 tokenizer postprocessing')
        if len(ids) > 512:
            raise ValueError(f'Wan umT5 input has {len(ids)} tokens. Shorten it to 512 including EOS.')
        result.append(ids)
    return result


class _TextProjection:
    """Keep the Q8 triple and release the expanded FP32 matrix after one product."""
    def __init__(self, tensors, prefix):
        self.packed = tuple(tensors[prefix + '.' + k] for k in ('weight', 'scales', 'biases'))

    def __call__(self, x):
        import mlx.core as mx
        # Same unpack, rounding and product as Shuttrr's _dequantize_lazy + nn.Linear.
        weight = mx.dequantize(*self.packed, **Q8).astype(self.packed[1].dtype).astype(mx.float32)
        y = x @ weight.T
        mx.eval(y)
        return y


PROJECTION_LIMIT = 950_000_000


def _encode_projections(reader, groups, xs, masks, dim, hidden, heads, report):
    """Follow the pinned upstream evaluation order. Only one matrix is unpacked at a time."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from shutter.families.wan.model.text_encoder import T5SelfAttentionBlock

    order=('attn.q','attn.k','attn.v','attn.o','ffn.fc1','ffn.gate_proj','ffn.fc2')
    class NextProjection:
        def __init__(self, name, stream):
            self.name, self.stream=name, stream

        def __call__(self, x):
            # A change to the order in upstream code fails on the tensor name.
            group=next(self.stream)
            return _TextProjection(group,self.name)(x)

    for i, keys in enumerate(groups):
        block=T5SelfAttentionBlock(dim,dim,hidden,heads,32,shared_pos=False)
        prefix=f'blocks.{i}.'
        expected=dict(tree_flatten(block.parameters()))
        matrices=[]
        for name in order:
            rows,cols=expected.pop(name+'.weight').shape
            packed=[prefix+name+'.'+suffix for suffix in ('weight','scales','biases')]
            for key,shape in zip(packed,((rows,cols//4),(rows,cols//64),(rows,cols//64))):
                if key not in reader.index or reader.index[key].shape!=shape:
                    raise ValueError('Invalid packed umT5 projection')
            matrices.append(packed)
        small=[prefix+k for k in expected]
        if set(keys)!=set(small).union(*matrices):
            raise ValueError('Unexpected umT5 projection layout')
        fixed=_local(reader.load(small),i)
        if any(fixed[k].shape!=v.shape for k,v in expected.items()):
            raise ValueError('Incorrect umT5 norm or position dimensions')
        block.load_weights([(k,v.astype(mx.float32)) for k,v in fixed.items()],strict=False)
        del expected,fixed
        for j in range(len(xs)):
            stream=reader.blocks(matrices)
            for name in order:
                part,leaf=name.split('.')
                setattr(getattr(block,part),leaf,NextProjection(prefix+name,stream))
            xs[j]=block(xs[j],mask=masks[j],pos_bias=None)
            mx.eval(xs[j])
            mx.synchronize()
            stream.close()
            mx.clear_cache()
        del block
        if mx.get_peak_memory()>PROJECTION_LIMIT:
            raise MemoryError('umT5 projection stage crossed its MLX working-set limit')
        report(.015+.125*(i+1)/len(groups),f'Encoding prompt · umT5 projections {i+1}/{len(groups)}')


def _encode(reader, sequences, report, *, dim=4096, hidden=10240, heads=64, layers=24,
            stream_projections=False):
    """Use the original float32 umT5 forward. Share block reads, not attention."""
    import mlx.core as mx
    from shutter.families.wan.model.text_encoder import T5SelfAttentionBlock, T5LayerNorm
    from shutter.core.text_encode import _dequantize_lazy

    groups, rest = _groups(reader.keys(), layers)
    names = ['token_embedding.' + x for x in ('weight', 'scales', 'biases')]
    if set(rest) != set(names + ['norm.weight']):
        raise ValueError('Unexpected umT5 embedding or final norm')
    # Gather each token once across both prompts. No 1.1 GB embedding table.
    unique = sorted({0, *(idx for ids in sequences for idx in ids)})
    rows = [reader.rows(k, unique) for k in names]
    table = mx.dequantize(*rows, **Q8).astype(mx.bfloat16).astype(mx.float32)
    index = {v: i for i, v in enumerate(unique)}
    xs, masks = [], []
    for ids in sequences:
        padded = ids + [0]*(512-len(ids))
        xs.append(table[mx.array([[index[idx] for idx in padded]])])
        masks.append(mx.array([[1]*len(ids) + [0]*(512-len(ids))]))
    mx.eval(xs, masks)
    mx.synchronize()
    del rows, table
    if stream_projections:
        old=mx.set_memory_limit(min(PROJECTION_LIMIT,mx.get_memory_limit()))
        try:
            _encode_projections(reader,groups,xs,masks,dim,hidden,heads,report)
        finally:
            mx.set_memory_limit(old)
        groups=[]
    for i, group in enumerate(reader.blocks(groups)):
        block = T5SelfAttentionBlock(dim, dim, hidden, heads, 32, shared_pos=False)
        packed = _local(group, i)
        weights = _dequantize_lazy(packed, Q8, mx)
        # Strict shape validation stays lazy, before replacing the seven linear
        # operators. Preserve both full-length prompt passes and the FP32 math.
        block.load_weights([(k, v.astype(mx.float32)) for k, v in weights.items()])
        for part, names in (('attn', ('q','k','v','o')), ('ffn', ('gate_proj','fc1','fc2'))):
            for name in names:
                setattr(getattr(block, part), name, _TextProjection(packed, part + '.' + name))
        del weights, group, packed
        for j in range(len(xs)):
            xs[j] = block(xs[j], mask=masks[j], pos_bias=None)
            mx.eval(xs[j])
        mx.synchronize()
        del block
        mx.clear_cache()
        report(.015 + .125*(i+1)/layers, f'Encoding prompt · umT5 {i+1}/{layers}')
    norm = T5LayerNorm(dim)
    norm.weight = reader.load(['norm.weight'])['norm.weight'].astype(mx.float32)
    if norm.weight.shape != (dim,):
        raise ValueError('Incorrect umT5 output dimension')
    embeddings = [mx.contiguous(norm(x)[0, :len(ids)]) for x, ids in zip(xs, sequences)]
    mx.eval(embeddings)
    return embeddings


def _trunk(cfg, reader, rest):
    import mlx.core as mx
    from shutter.families.wan import loader
    from shutter.families.wan.model.dit import WanModel

    model = WanModel(loader.model_config(cfg, num_layers=0))
    loader.quantize_module(model, Q8)
    loader.load_checked(model, list(reader.load(rest).items()))
    mx.eval(model.parameters())
    return model


def _block(cfg):
    from shutter.families.wan import loader
    from shutter.families.wan.model.transformer import WanAttentionBlock

    shell = WanAttentionBlock(dim=cfg['dim'], ffn_dim=cfg['ffn_dim'], num_heads=cfg['num_heads'],
                              window_size=(-1, -1), qk_norm=cfg['qk_norm'],
                              cross_attn_norm=cfg['cross_attn_norm'], eps=1e-6)
    loader.quantize_module(shell, Q8, prefix='blocks.0.')
    return shell


class _Blocks:
    """One MLX shell. The reader can fetch the next group during evaluation."""
    def __init__(self, cfg, reader, groups):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        self.reader, self.groups = reader, groups
        self.shell = _block(cfg)
        self.shapes = {k: v.shape for k, v in tree_flatten(self.shell.parameters())}
        self.empty = [(k, mx.zeros((0,), dtype=mx.uint8)) for k in self.shapes]
        self.shell.load_weights(self.empty, strict=False)

    def __len__(self):
        return len(self.groups)

    def __iter__(self):
        for i, group in enumerate(self.reader.blocks(self.groups)):
            weights = _local(group, i)
            if {k: v.shape for k, v in weights.items()} != self.shapes:
                raise ValueError(f'Unexpected DiT tensor layout in block {i}')
            self.shell.load_weights(list(weights.items()), strict=False)
            del weights, group
            try:
                yield self
            finally:
                self.shell.load_weights(self.empty, strict=False)

    def __call__(self, x, **kw):
        # The model iterates callables. Evaluate results before detaching the
        # shell, including when the next read or generation is interrupted.
        import mlx.core as mx
        out = self.shell(x, **kw)
        mx.eval(out)
        mx.synchronize()
        return out


def _resident_blocks(cfg, reader, groups):
    """Benchmark-only control. The encoder and VAE never coexist with the DiT."""
    import mlx.core as mx
    blocks = []
    for i, group in enumerate(reader.blocks(groups)):
        block = _block(cfg)
        block.load_weights(list(_local(group, i).items()))
        mx.eval(block.parameters())
        blocks.append(block)
        del group
    return blocks


def _denoise(reader, cfg, p, embeddings, report, control, info):
    import mlx.core as mx
    from shutter.families.wan.model.scheduler import FlowUniPCScheduler
    from shutter.families.wan.spec import latent_geometry

    start = time.monotonic()
    groups, rest = _groups(reader.keys(), cfg['num_layers'])
    model = _trunk(cfg, reader, rest)
    blocks = _resident_blocks(cfg, reader, groups) if control else _Blocks(cfg, reader, groups)
    # MLX Module otherwise treats a Python container as a parameter list.
    del model['blocks']
    object.__setattr__(model, 'blocks', blocks)
    shape = latent_geometry(cfg, p['height'], p['width'], p['frames'])
    grid = shape['t'], shape['h']//2, shape['w']//2
    batch = len(embeddings)
    context = model.embed_text(embeddings)
    rope = model.prepare_rope([grid]*batch)
    mx.eval(context, rope)
    info['timings']['dit_load_s'] = time.monotonic() - start
    start = time.monotonic()
    mx.random.seed(p['seed'])
    sampler = FlowUniPCScheduler(num_train_timesteps=1000)
    sampler.set_timesteps(p['steps'], shift=p['sample_shift'])
    sigmas = sampler.sigmas.tolist()
    if sigmas[0] >= 1 or any(a <= b for a, b in zip(sigmas, sigmas[1:])):
        raise ValueError('UniPC schedule lost precision. Use fewer steps or a sample_shift closer to 5.')
    latents = mx.random.normal((16, shape['t'], shape['h'], shape['w']))
    mx.eval(latents)
    for i, t in enumerate(sampler.timesteps.tolist()):
        preds = model([latents]*batch, t=mx.array([t]*batch), context=context,
                      seq_len=shape['tokens'], rope_cos_sin=rope)
        pred = preds[0] if batch == 1 else preds[1] + p['guidance']*(preds[0]-preds[1])
        del preds
        latents = sampler.step(pred[None], t, latents[None]).squeeze(0)
        mx.eval(latents)
        del pred
        report(.15 + .65*(i+1)/p['steps'], f'Denoising · step {i+1}/{p["steps"]}')
    mx.synchronize()
    info['timings']['denoise_s'] = time.monotonic() - start
    if not mx.all(mx.isfinite(latents)).item():
        raise ValueError('Wan denoising produced non-finite latents')
    return latents


def _chunks(vae, latents, p, report):
    """Preserve causal history across temporal chunks. Tiling is explicit opt-in."""
    import mlx.core as mx
    from shutter.families.wan.model.vae import _compact_cache

    if p['vae_tile']:
        from shutter.families.wan.model.tiling import TilingConfig
        report(.83, 'Decoding 256 px spatial tiles · 64 px overlap')
        video = vae.decode_tiled(latents[None], TilingConfig.spatial_only(TILE, 64))
        mx.eval(video)
        for i in range(0, video.shape[2], 4):
            yield video[0, :, i:i+4]
        return
    z = latents[None] / vae.inv_std.reshape(1, -1, 1, 1, 1) + vae.mean.reshape(1, -1, 1, 1, 1)
    x = vae.conv2(z)
    cache = [None] * vae._count_decoder_cache_slots()
    for i in range(x.shape[2]):
        chunk = vae.decoder(x[:, :, i:i+1], feat_cache=cache, feat_idx=[0])
        _compact_cache(cache)
        chunk = mx.clip(chunk, -1, 1)
        mx.eval(chunk, *[c for c in cache if isinstance(c, mx.array)])
        yield chunk[0]
        del chunk


def _mp4_command(exe, path, p):
    return [exe, '-nostdin', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo',
            '-pix_fmt', 'rgb24', '-s:v', f'{p["width"]}x{p["height"]}', '-r', str(p['fps']),
            '-i', 'pipe:0', '-an', '-vcodec', 'libx264', '-threads', '1', '-crf', '18',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-n', str(path)]


def _decode(reader, latents, folder, p, report, info):
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten
    from PIL import Image
    from imageio_ffmpeg import get_ffmpeg_exe
    from shutter.families.wan.model.vae import WanVAE

    start = time.monotonic()
    vae = WanVAE(z_dim=16)
    shapes = {k: w.shape for k, w in tree_flatten(vae.parameters())
              if k.startswith(('conv2.', 'decoder.'))}
    if set(reader.keys()) != shapes.keys():
        raise ValueError('Unexpected Wan VAE decoder parameters')
    weights = reader.load(list(shapes))
    if any(w.shape != shapes[k] or w.dtype != mx.float32 for k, w in weights.items()):
        raise ValueError('Unexpected Wan VAE shape or dtype')
    vae.load_weights(list(weights.items()), strict=False)
    del weights
    mx.eval(vae.parameters())
    info['timings']['vae_load_s'] = time.monotonic() - start
    start = time.monotonic()
    frames = folder/'frames'
    if p['export_frames']:
        frames.mkdir()
    tmp = folder/'encoding.mp4'
    rgb = hashlib.sha256()
    n = 0
    proc = subprocess.Popen(_mp4_command(get_ffmpeg_exe(), tmp, p), stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, bufsize=1024*1024)
    try:
        with proc.stdin as pipe:
            for chunk in _chunks(vae, latents, p, report):
                # C,T,H,W -> T,H,W,C. Cast the same way as Shuttrr's reference.
                v = np.asarray(chunk.transpose(1, 2, 3, 0))
                if v.shape[1:] != (p['height'], p['width'], 3) or not np.isfinite(v).all():
                    raise ValueError('Wan VAE produced invalid output')
                pixels = np.ascontiguousarray(np.clip((v+1.0)/2.0*255.0, 0, 255), dtype=np.uint8)
                del v, chunk
                for frame in pixels:
                    rgb.update(frame)
                    pipe.write(frame)
                    if p['export_frames']:
                        Image.fromarray(frame).save(frames/f'{n:06d}.png')
                    n += 1
                report(.83 + .16*n/p['frames'], f'Decoding and exporting · frame {n}/{p["frames"]}')
        if proc.wait(timeout=60) or n != p['frames'] or not tmp.stat().st_size:
            raise RuntimeError('MP4 encoding failed or Wan returned a different frame count')
        tmp.replace(folder/'video.mp4')
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        tmp.unlink(missing_ok=True)
    info['timings']['decode_and_export_s'] = time.monotonic() - start
    info.update(rgb_sha256=rgb.hexdigest(), frames_generated=n, mp4_bytes=(folder/'video.mp4').stat().st_size)


def _import_runtime():
    if not (SHUTTRR/'shutter/families/wan/model/LICENSE.mlx-video').is_file():
        raise RuntimeError(f'Missing Shuttrr source at {SHUTTRR}. Install pinned video dependencies.')
    if str(SHUTTRR) not in sys.path:
        sys.path.insert(0, str(SHUTTRR))
    import mlx.core as mx
    if not mx.metal.is_available():
        raise RuntimeError('Wan generation requires MLX with Metal support')
    return mx


def generate(params, model_dir: Path, output_dir: Path, budget_bytes: int, progress,
             *, resident_control=False):
    """Generate a video in a private job folder. The control flag is benchmark-only."""
    start = time.monotonic()
    p = validate(params)
    estimate = estimate_bytes(p, resident_control=resident_control)
    if not 5*GB <= budget_bytes <= 8*GB:
        raise ValueError('Wan profiles must stay between 5 and 8 GB')
    if estimate > budget_bytes:
        raise ValueError(f'Estimated {estimate/GB:.2f} GB exceeds this budget. Try 320x192, '
                         '17 frames or explicitly enable tiled VAE decoding (can alter pixels).')
    root = Path(model_dir)
    folder = Path(output_dir)
    cfg = _manifest(root)
    progress(.005, 'Preparing the pinned Wan 2.1 MLX runtime')
    mx = _import_runtime()
    from media_stream import StreamingWeights
    import numpy as np
    from shutter.families.wan.spec import NEG_PROMPT

    report = dict(backend=VARIANT, runtime=SHUTTRR_REV, estimated_bytes=estimate,
                  mode='resident_dit_control' if resident_control else 'ssd_double_buffer',
                  settings={k: p[k] for k in DEFAULTS if k != 'negative_prompt'},
                  scheduler='UniPC', shift=p['sample_shift'], decoder='fp32',
                  default_negative_prompt=p['guidance'] > 1 and not p['negative_prompt'],
                  negative_prompt_sha256=hashlib.sha256(
                      (p['negative_prompt'] or NEG_PROMPT).encode()).hexdigest() if p['guidance'] > 1 else None,
                  timings={}, stream={}, mlx_stages={})
    prev_limit = mx.set_memory_limit(min(mx.get_memory_limit(), budget_bytes - 800_000_000))
    prev_cache = mx.set_cache_limit(32*1024*1024)
    mx.reset_peak_memory()

    def release(stage):
        mx.synchronize()
        gc.collect()
        mx.clear_cache()
        report['mlx_stages'][stage] = dict(cumulative_peak_bytes=mx.get_peak_memory(),
                                           active_after_release_bytes=mx.get_active_memory())
        if mx.get_peak_memory() > budget_bytes - 800_000_000:
            raise MemoryError('MLX crossed the worker reserve. Try a smaller resolution or tiled VAE.')

    try:
        sequences = _tokenize(root, p)
        report['prompt_token_counts'] = list(map(len, sequences))
        with StreamingWeights(root/'text_encoder_q8', budget_bytes) as reader:
            embeddings = _encode(reader, sequences, progress,stream_projections=p['stream_projections'])
            report['stream']['text_encoder'] = reader.stats()
        del reader
        release('text_encoder')
        report['timings']['prompt_s'] = time.monotonic() - start
        progress(.15, 'Prompt ready · loading diffusion transformer')
        with StreamingWeights(root/'dit', budget_bytes) as reader:
            latents = _denoise(reader, cfg, p, embeddings, progress, resident_control, report)
            report['stream']['dit'] = reader.stats()
        del reader, embeddings
        release('dit')
        report['latent_sha256'] = hashlib.sha256(np.ascontiguousarray(latents)).hexdigest()
        progress(.82, 'Denoiser released · loading causal VAE')
        with StreamingWeights(root/'vae', budget_bytes) as reader:
            _decode(reader, latents, folder, p, progress, report)
            report['stream']['vae'] = reader.stats()
        del reader, latents
        release('vae')
        report['mlx_peak_bytes'] = mx.get_peak_memory()
        report['timings']['total_s'] = time.monotonic() - start
        progress(1.0, 'MP4 export complete')
        return report
    finally:
        mx.synchronize()
        mx.clear_cache()
        mx.set_cache_limit(prev_cache)
        mx.set_memory_limit(prev_limit)
