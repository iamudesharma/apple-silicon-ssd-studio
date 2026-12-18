"""Low-overhead host intervals and Metal command buffer timestamps."""
def hooks(root, patch):
    path = root/'src'
    hdr = f'#include "{path}/profile.h"\n'
    patch('ggml/src/ggml-backend.cpp', [
        ('// backend buffer type\n\nconst char * ggml_backend_buft_name',
         hdr+f'#include "{path}/profile.inc"\n\nconst char * ggml_backend_buft_name'),
        ('    // read before the previous split, wait for the copy only',
         """    const auto * hand=q4_next();
    if (hand->encode && hand->source==input) {
        GGML_ASSERT(hand->destination==input_cpy);
        return false;
    }
    // read before the previous split, wait for the copy only"""),
        ('        // ensure the previous split\'s async work has completed', '''        auto * trace=q4_prof();
        static thread_local bool dumped=false;
        if (!dumped && trace && trace->tokens==1 && getenv("Q4_DUMP_SPLITS")) {
            for (int j=0;j<sched->n_splits;++j) {
                auto & s=sched->splits[j];
                fprintf(stderr,"split %d %s %d",j,ggml_backend_name(sched->backends[s.backend_id]),s.graph.n_nodes);
                for (int k=0;k<s.n_inputs;++k) fprintf(stderr," %s",s.inputs[k]->name);
                fprintf(stderr,"\\n");
                if (j>9 && j<79) continue;
                for (int k=0;k<s.graph.n_nodes;++k) {
                    auto * n=s.graph.nodes[k];
                    if (ggml_op_is_empty(n->op)) continue;
                    fprintf(stderr,"node %d %d %s %s %lldx%lldx%lld",j,k,ggml_op_desc(n),n->name,
                        (long long)n->ne[0],(long long)n->ne[1],(long long)n->ne[2]);
                    for(int u=0;u<6 && n->src[u];++u) fprintf(stderr," %s",n->src[u]->name);
                    fprintf(stderr,"\\n");
                }
            }
            dumped=true;
        }
        double split_start=trace ? q4_clock_ms() : 0.0;
        // ensure the previous split's async work has completed'''),
        ('        if (!sched->callback_eval) {\n            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);',
         f'#include "{path}/handoff.inc"\n#include "{path}/chain.inc"\n'+'''        double compute_start=trace ? q4_clock_ms() : 0.0;
        if (!sched->callback_eval) {
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);'''),
         ('        // record the event of this split', '''        if (consuming) GGML_ASSERT(!hand->encode && !hand->join_reads && "routed dispatch lost");
        if (!hand->encode) *hand={};
        if (trace) {
            double dt=q4_clock_ms()-compute_start;
            trace->inputs+=compute_start-split_start;
            trace->nodes+=split->graph.n_nodes;
            if (ggml_backend_dev_type(ggml_backend_get_device(split_backend))==GGML_BACKEND_DEVICE_TYPE_CPU) {
                trace->cpu+=dt; trace->cpu_splits++;
            } else {
                trace->metal+=dt; trace->gpu_splits++;
            }
        }
''' + f'#include "{path}/chain_end.inc"\n        // record the event of this split')])
    patch('src/llama-context.cpp',[
        ('#include "llama-context.h"',hdr+'#include "llama-context.h"'),
        ('    // FIXME: if multiple single tokens are evaluated',f'#include "{path}/profile_dump.inc"\n    // FIXME: if multiple single tokens are evaluated'),
        ('    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);',
         '''    auto * trace=q4_prof();
    if (trace && !trace->start) trace->start=q4_clock_ms();
    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (trace) trace->submit=q4_clock_ms();''')])
    patch('ggml/src/ggml-metal/ggml-metal-device.m',[
        ('#import "ggml-metal-device.h"',hdr+'#import "ggml-metal-device.h"'),
        ('        case GGML_OP_DSV4_HC_COMB:', '''        case GGML_OP_CUSTOM: {
            const char * name=ggml_internal_op_id(op);
            return name && (!strcmp(name,"q4d_conv") || !strcmp(name,"q4d_mixer") || !strcmp(name,"q4d_shared") ||
                !strcmp(name,"q4d_gate") || !strcmp(name,"q4d_post") ||
                !strcmp(name,"q4d_ffn") || !strcmp(name,"q4d_swiglu") || !strcmp(name,"q4d_delta") ||
                !strcmp(name,"q4d_conv_norm") || !strcmp(name,"q4d_gate_norm") || !strcmp(name,"q4d_finish"));
        }
        case GGML_OP_DSV4_HC_COMB:'''),
        ('struct ggml_metal_encoder {','struct ggml_metal_encoder {\n    struct q4_chain * chain;'),
        ('    [encoder->obj dispatchThreadgroups:MTLSizeMake(tg0, tg1, tg2)',
         '''    if (encoder->chain) {
        struct q4_chain * c=encoder->chain;
        GGML_ASSERT(c->count<128);
        unsigned j=3*c->count++;
        c->sizes[j]=tg0;
        c->sizes[j+1]=tg1;
        c->sizes[j+2]=tg2;
        [encoder->obj dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)c->grids
            indirectBufferOffset:j*sizeof(uint32_t) threadsPerThreadgroup:MTLSizeMake(tptg0,tptg1,tptg2)];
        return;
    }
    if (q4_prof()) ++q4_prof()->dispatches;
    [encoder->obj dispatchThreadgroups:MTLSizeMake(tg0, tg1, tg2)'''),
        ('    [res->obj retain];\n\n    return res;\n}\n\nvoid ggml_metal_encoder_free',
         f'#include "{path}/handoff.m.inc"\n#include "{path}/indirect.m.inc"\n'+'    [res->obj retain];\n\n    return res;\n}\n\nvoid ggml_metal_encoder_free')])
    patch('ggml/src/ggml-metal/ggml-metal-context.m',[
        ('#import "ggml-metal-context.h"',hdr+'#import "ggml-metal-context.h"'),
        ('    // wait for any backend operations to finish', '''    struct q4_profile * trace=q4_prof();
    const double t0=trace ? q4_clock_ms() : 0;
    if (trace && ctx->cmd_buf_last) trace->fences++;
    // wait for any backend operations to finish'''),
        ('    // check status of all command buffers', '''    if (trace) trace->sync+=q4_clock_ms()-t0;
    // check status of all command buffers'''),
        ('            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs_ext[i];',
         '            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs_ext[i];\n'+f'#include "{path}/profile_gpu.inc"'),
        ('                ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i0, i1,',
         '''                struct q4_handoff * pending=q4_next();
                pending->can_delay=1;
                ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i0, i1,'''),
        ('                [cmd_buf commit];\n\n                // checked and released', f'#include "{path}/chain.m.inc"\n'+'''                if (q4_prof()) {
                    NSString * category=@"q4_other";
                    for (int j=i0; j<i1; ++j) {
                        struct ggml_tensor * t=gf->nodes[j];
                        if (t->op==GGML_OP_GATED_DELTA_NET) { category=@"q4_gdn"; break; }
                        if (t->op==GGML_OP_FLASH_ATTN_EXT || t->op==GGML_OP_SOFT_MAX ||
                            strstr(t->name,"attn_q") || strstr(t->name,"qsa")) category=@"q4_qsa";
                    }
                    cmd_buf.label=category;
                }
                q4_finish_reads(pending);
                pending->can_delay=0;
                [cmd_buf commit];

                // checked and released''')])
    patch('ggml/src/ggml-metal/ggml-metal-device.cpp',[
        ('    GGML_ASSERT(ne12 <= INT16_MAX && ne13 <= INT16_MAX);\n    const int16_t r2 = (int16_t) (ne12 / ne02);\n    const int16_t r3 = (int16_t) (ne13 / ne03);\n\n    snprintf(base, 256, "kernel_mul_mv_%s_%s%s",',
         '''    // Qwen4 single-token K-quant rows have no cross-SIMD reduction.
    // Only vary independent row groups, never a reduction width.
    if (ne11==1 && ne12==1 && ne13==1 &&
        (tsrc0==GGML_TYPE_Q4_K || tsrc0==GGML_TYPE_Q5_K || tsrc0==GGML_TYPE_Q6_K)) {
        int tile=(tsrc0==GGML_TYPE_Q4_K && ne00==256 && ne01==8192 && getenv("Q4_QUADS")) ? 4 : 0;
        if (const char * test=getenv("Q4_DENSE_TEST")) tile=atoi(test);
        if ((tile==1 || tile==2 || tile==4 || tile==8 || tile==16) && ne01%(nr0*tile)==0) nsg=tile;
    }
    // Select the row count at pipeline compilation to avoid increasing
    // register pressure in the other kernels. Keep the reduction width.
    if (ne11==1 && ne12==1 && ne13==1 && ne02==1 && ne03==1 &&
        tsrc1==GGML_TYPE_F32 && ggml_is_contiguous(op->src[1])) {
        if (tsrc0==GGML_TYPE_Q4_K && ne00==256 && ne01==8192 && getenv("Q4_QUADS")) {
            nr0=4*N_R0_Q4_K;
        } else if (const char * choice=getenv("Q4_TILE")) {
            int rows=atoi(choice);
            if (rows==8) {
                bool large=(tsrc0==GGML_TYPE_Q4_K && ne00==2048 && ne01==12288) ||
                           (tsrc0==GGML_TYPE_Q5_K && ne00==2048 && ne01==248320) ||
                           (tsrc0==GGML_TYPE_Q6_K && ne00==4096 && ne01==2048) ||
                           (tsrc0==GGML_TYPE_Q8_0 && ne00==512 && ne01==2048);
                rows=large ? 4 : 0;
            }
            int groups=tsrc0==GGML_TYPE_Q8_0 ? 1 : nsg;
            if ((tsrc0==GGML_TYPE_Q4_K || tsrc0==GGML_TYPE_Q5_K ||
                 tsrc0==GGML_TYPE_Q6_K || tsrc0==GGML_TYPE_Q8_0) &&
                (rows==1 || rows==2 || rows==4) && ne01%(rows*groups)==0)
                nr0=rows;
        }
    }
    GGML_ASSERT(ne12 <= INT16_MAX && ne13 <= INT16_MAX);
    const int16_t r2 = (int16_t) (ne12 / ne02);
    const int16_t r3 = (int16_t) (ne13 / ne03);

    snprintf(base, 256, "kernel_mul_mv_%s_%s%s",'''),
        ('snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_split=%d", base, nsg, ne12, r2, r3, split);',
         'snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_split=%d_rows=%d", base, nsg, ne12, r2, r3, split, nr0);'),
        ('ggml_metal_cv_set_bool (cv, split,          FC_MUL_MV + 5);',
         '''ggml_metal_cv_set_bool (cv, split,          FC_MUL_MV + 5);
        ggml_metal_cv_set_int16(cv, nr0,            FC_MUL_MV + 6);''')])
