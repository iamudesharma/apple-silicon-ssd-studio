"""Launch the single-slot native API, with model streaming always enabled."""
import argparse
import hashlib
import os
from pathlib import Path

from budgets import LauncherParser, MAX_MIB, PROFILES
from download import FILES, DRAFT
from header import header

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = 'qwen4-35b-a3b'


class NativeParser(LauncherParser):
    def parse_args(self,args=None,namespace=None):
        opts=super().parse_args(args,namespace)
        # Keep the non-speculative decoder unchanged. Resolve defaults here
        # so benchmark captures include the concrete kernel and queue settings.
        optimized=(opts.dflash2 and opts.verify_mode=='optimized' and opts.backend=='metal'
                   and opts.verify_mv and opts.project and opts.pipeline
                   and not (opts.group_experts or opts.verify_groups))
        if opts.verify_dense is None:
            opts.verify_dense=124 if optimized else 0
        if opts.queue_depth is None:
            opts.queue_depth=8 if optimized else 4
        if opts.route_plan is None:
            opts.route_plan=optimized
        return opts


def parser():
    p = NativeParser(description=__doc__)
    p.add_argument('--model',type=Path,default=ROOT/'models'/FILES[0][0])
    p.add_argument('--dflash2',action='store_true',help='use the optional Q8_0 attention-mixer drafter with full target verification')
    p.add_argument('--draft-min-prob',type=float,default=0.0,help='stop proposing at a low confidence token, between 0 and 1')
    p.add_argument('--draft-width',type=int,default=5,help='maximum candidate tokens per DFlash2 cycle')
    p.add_argument('--verify-groups',action='store_true',help='test repeated expert results against the separate projections')
    p.add_argument('--group-experts',action='store_true',help='experimental batched IQ projection of repeated routes')
    p.add_argument('--verify-mv',action=argparse.BooleanOptionalAction,default=True,help='use the ordinary Metal matrix-vector reduction on narrow draft verification batches')
    p.add_argument('--verify-mode',choices=('optimized','classic'),default='optimized',
                   help='DFlash2 only. Classic restores four-row queues and ordinary narrow matvecs')
    p.add_argument('--verify-dense',type=int,choices=range(128),metavar='MASK',
                   help='pair columns (Q5_K=1 Q4_K=2 Q6_K=4 Q8_0=8 Q4 mixer=16), tile rows (Q5 head=32 Q4 QKV=64)')
    p.add_argument('--queue-depth',type=int,choices=(4,8))
    p.add_argument('--route-plan',action=argparse.BooleanOptionalAction,help='schedule known multi-row SSD reads before waiting')
    p.add_argument('--batch-project',choices=('off','on','verify','handoff'),default='off',
                   help='multi-row expert dispatch, optional bitwise validation or Metal handoff')
    p.add_argument('--share-scratch',action=argparse.BooleanOptionalAction,default=True,help='share temporary Metal workspace between sequential target and draft graphs')
    p.add_argument('--adaptive-draft',action=argparse.BooleanOptionalAction,default=False,help='measure serial and draft latency and back off for slow requests')
    p.add_argument('--port',type=int,default=8080)
    p.add_argument('--config',type=Path,help='TOML memory settings, also Q4_CONFIG (see examples/profiles.toml)')
    p.add_argument('--memory-profile',choices=PROFILES,
                   help='process budget, also Q4_MEMORY_PROFILE (default balanced, 10 GB)')
    p.add_argument('--memory-mib',type=int,
                   help=f'process cap in MiB, also Q4_MEMORY_MIB (512 to {MAX_MIB}, caps a simultaneous profile)')
    p.add_argument('--cache-mib',type=int,
                   help='expert cache ceiling within the process cap, also Q4_CACHE_MIB')
    p.add_argument('--ctx',type=int,default=4096)
    p.add_argument('--reasoning',choices=('off','on','auto'),default='off',
                   help='thinking mode for the chat template, off for historical benchmarks')
    p.add_argument('--readers',type=int,default=6)
    p.add_argument('--prefetch',type=int,default=8)
    p.add_argument('--backend',choices=['cpu','metal'],default='metal')
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--stats',action='store_true',help='print cumulative JSON counters to stderr')
    p.add_argument('--no-cache-prompt',action='store_true',help='reprocess each full prompt for independent comparisons')
    p.add_argument('--handoff',action=argparse.BooleanOptionalAction,default=True,help='combine single-row routed work with the next Metal graph')
    p.add_argument('--quad-mixer',action=argparse.BooleanOptionalAction,default=True,help='use all SIMD lanes on Q4_K 256x8192 projections')
    p.add_argument('--split-reads',action=argparse.BooleanOptionalAction,default=True,help='queue the three demand ranges independently')
    p.add_argument('--pipeline',action=argparse.BooleanOptionalAction,default=True,help='pipeline prompt rows on Metal up to --queue-depth')
    p.add_argument('--profile',action='store_true',help='record per-graph CPU and GPU timings')
    p.add_argument('--log-routes',action='store_true',help='log selected IDs for offline cache analysis')
    p.add_argument('--overlap',action=argparse.BooleanOptionalAction,default=True,help='encode Metal work during demand reads and join before commit')
    p.add_argument('--dump-splits',action='store_true',help='dump the first decode graph to stderr with --profile')
    p.add_argument('--pair',action=argparse.BooleanOptionalAction,default=True,help='conditionally execute a second graph on a GPU cache hit')
    p.add_argument('--triple',action=argparse.BooleanOptionalAction,default=False,help='allow a third graph on consecutive full GPU cache hits')
    p.add_argument('--fuse-dense',action=argparse.BooleanOptionalAction,default=True,help='use fused single-token Metal graph operations')
    p.add_argument('--compact',action=argparse.BooleanOptionalAction,default=True,help='size cache slots to the packed matrix formats')
    p.add_argument('--project',action=argparse.BooleanOptionalAction,default=True,help='share expert activation loads across adjacent rows')
    p.add_argument('--tile-dense',action=argparse.BooleanOptionalAction,default=True,help='specialize Metal matrix-vector row counts')
    p.add_argument('--fuse-shared',action=argparse.BooleanOptionalAction,default=True,help='combine shared Q8 gate, up and SwiGLU with --fuse-dense')
    p.add_argument('--fuse-norm',action=argparse.BooleanOptionalAction,default=True,help='fuse Gated DeltaNet normalization in Metal decode')
    p.add_argument('--fuse-down',action=argparse.BooleanOptionalAction,default=True,help='combine Q8 shared down projection, gating and residuals')
    return p


def command(a, benchmark=False):
    exe = ROOT/'build/bin/llama-server'
    if not exe.is_file():
        raise SystemExit('Build first with tools/build.sh')
    if not a.model.is_file() or a.model.suffix!='.gguf':
        raise SystemExit(f'Missing model {a.model}. Run python3 tools/download.py first.')
    with a.model.open('rb') as f:
        p,t,_ = header(f)
    if p.get('general.architecture',[None,None])[1]!=b'qwen4exp' or 'blk.39.ffn_gate_exps.weight' not in t:
        raise SystemExit('Expected a Qwen4-35B-A3B qwen4exp GGUF trunk with separate experts.')
    if a.model.name==FILES[0][0]:
        for name,size,_ in FILES:
            path = a.model.with_name(name)
            if not path.is_file() or path.stat().st_size!=size:
                raise SystemExit('Expected both complete GGUF shards: '+str(path))
    for key,value,low,high in [('context',a.ctx,128,32768),('batch',a.batch,1,128),
                                ('memory',a.memory_mib,512,MAX_MIB),('cache',a.cache_mib,1,a.memory_mib),
                                ('prefetch',a.prefetch,0,8),('readers',a.readers,1,16),('port',a.port,1,65535)]:
        if not low<=value<=high:
            raise SystemExit(f'{key} must be {low}..{high}')
    env = {k:v for k,v in os.environ.items() if not k.startswith(('LLAMA_ARG_', 'Q4_'))}
    env.update(Q4_STREAM='1', Q4_METAL=str(int(a.backend=='metal')),
               Q4_MEMORY_MIB=str(a.memory_mib),Q4_CACHE_MIB=str(a.cache_mib),
               Q4_READERS=str(a.readers),Q4_PREFETCH=str(a.prefetch),Q4_CONTEXT=str(a.ctx))
    if a.stats or benchmark:
        env['Q4_STATS']='1'
    if a.log_routes:
        env['Q4_ROUTES']='1'
    if a.handoff and a.backend=='metal':
        env['Q4_HANDOFF']='1'
        if a.overlap:
            env['Q4_OVERLAP']='1'
        if a.pair:
            env['Q4_PAIR']='1'
            if a.triple:
                env['Q4_TRIPLE']='1'
    if a.quad_mixer and a.backend=='metal':
        env['Q4_QUADS']='1'
    if a.fuse_dense and a.backend=='metal':
        env['Q4_DENSE']=str(63+64*a.fuse_shared+128*a.fuse_norm+256*a.fuse_down)
    if a.backend=='metal' and a.project:
        env['Q4_PROJECT']='1'
    if a.batch_project!='off' or a.route_plan or a.queue_depth!=4:
        if not (a.backend=='metal' and a.pipeline and a.project):
            raise SystemExit('multi-row routes require Metal pipeline and project')
        if a.group_experts or a.verify_groups:
            raise SystemExit('multi-row routes and group-experts require separate runs')
        if a.batch_project=='handoff' and not a.handoff:
            raise SystemExit('batch handoff requires --handoff')
        if a.batch_project!='off':
            env['Q4_BATCH_PROJECT']='1' if a.batch_project=='on' else a.batch_project
        if a.route_plan or a.batch_project=='handoff':
            env['Q4_ROUTE_PLAN']='1'
        env['Q4_QUEUE_DEPTH']=str(a.queue_depth)
    if a.verify_dense:
        if not (a.dflash2 and a.verify_mv and a.backend=='metal'):
            raise SystemExit('--verify-dense requires Metal DFlash2 with --verify-mv')
        env['Q4_VERIFY_DENSE']=str(a.verify_dense)
    if a.backend=='metal' and a.tile_dense:
        env['Q4_TILE']='8'
    if a.split_reads:
        env['Q4_SPLIT_READS']='1'
    if a.compact:
        env['Q4_COMPACT']='1'
    if a.group_experts or a.verify_groups:
        if not (a.project and a.pipeline and a.backend == 'metal'):
            raise SystemExit('--group-experts requires --project --pipeline and Metal')
        env['Q4_GROUP_EXPERTS']='verify' if a.verify_groups else '1'
    if a.pipeline and a.backend=='metal':
        env['Q4_PIPELINE']='1'
    if a.profile:
        env['Q4_PROFILE']='1'
        if a.dump_splits:
            env['Q4_DUMP_SPLITS']='1'
    args = [str(exe),'-m',str(a.model),'-a',MODEL_ID,'--offline','--no-ui','--metrics',
            '--cors-origins','localhost','--no-agent',
            '--host','127.0.0.1','--port',str(a.port),'-np','1','--fit','off',
            '--load-mode','none','--lazy-mode','off','--moe-cache-mib','0',
            '--cache-ram','0','--ctx-checkpoints','0','--no-context-shift',
            '--no-warmup','--no-repack','--jinja','--reasoning',a.reasoning,
            '-c',str(a.ctx),'-b',str(a.batch),'-ub',str(a.batch),'-t','6','-tb','6']
    if a.backend=='cpu':
        args += ['-ngl','0','--no-op-offload','--no-kv-offload','-dev','none']
    else:
        args += ['-ngl','all']
    if a.dflash2:
        if not 0 <= a.draft_min_prob < 1:
            raise SystemExit('--draft-min-prob must be between 0 (inclusive) and 1 (exclusive)')
        if a.backend != 'metal' or not 1 <= a.draft_width <= min(a.batch-1,15):
            raise SystemExit('DFlash2 needs Metal and 1–15 candidates with room for the anchor in --batch')
        draft = a.model.with_name(DRAFT[0])
        if not draft.is_file() or draft.stat().st_size != DRAFT[1]:
            raise SystemExit('Missing complete DFlash2 drafter. Run python3 tools/download.py --draft-only')
        with draft.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest() != DRAFT[2]:
                raise SystemExit('DFlash2 SHA-256 mismatch')
        env['Q4_DFLASH']='1'
        if a.verify_mv:
            env['Q4_VERIFY_MV']='1'
        if a.share_scratch:
            env['Q4_SHARE_SCRATCH']='1'
        if a.adaptive_draft:
            env['Q4_ADAPTIVE_DRAFT']='1'
        args += ['--spec-type','draft-dflash2','--model-draft',str(draft),
                 '--spec-draft-n-max',str(a.draft_width),'--spec-draft-n-min','1',
                 '--spec-draft-p-min',str(a.draft_min_prob),'--spec-draft-ngl','all']
    elif a.adaptive_draft:
        raise SystemExit('--adaptive-draft requires --dflash2')
    if benchmark or a.no_cache_prompt:
        args.append('--no-cache-prompt')
    return args,env


if __name__=='__main__':
    argv,env = command(parser().parse_args())
    os.execve(argv[0],argv,env)
