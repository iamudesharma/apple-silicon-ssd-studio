"""Fusion points in the pinned text graph. Preserve other models and shapes."""


def dense_graph(root):
    return [
        ('''    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);''',
         '''    ggml_tensor * conv_input = nullptr;
    ggml_tensor * decoded = nullptr;
    bool normalized_qk=false;
    if (model.q4_stream && q4_dense(32) && n_seqs==1 && n_seq_tokens==1 &&
            conv_kernel_size==4 && conv_channels==8192 && !cparams.rs_replay &&
            cparams.n_rs_seq==0 && conv_kernel->type==GGML_TYPE_F32 &&
            conv_states_all->type==GGML_TYPE_F32 && conv_states_all->ne[0]==3*8192 &&
            ggml_is_contiguous(qkv_mixed)) {
        auto * rows=build_rs(inp,conv_states_all,3*8192,1);
        normalized_qk=q4_dense(128) && head_k_dim==128 && num_k_heads==16 &&
                      head_v_dim==128 && num_v_heads==32;
        auto * both=q4_fuse(ctx0,normalized_qk ? "q4d_conv_norm" : "q4d_conv",
                           8192,4,{rows,qkv_mixed,conv_kernel});
        if (normalized_qk) q4_norm_params(both,hparams.f_norm_rms_eps,true);
        decoded=ggml_view_1d(ctx0,both,8192,0);
        auto * last=ggml_view_1d(ctx0,both,3*8192,8192*sizeof(float));
        auto * cell=ggml_view_1d(ctx0,conv_states_all,3*8192,
                                mctx_cur->get_head()*conv_states_all->nb[1]);
        ggml_build_forward_expand(gf,ggml_cpy(ctx0,last,cell));
    } else {
        conv_input=build_conv_state_at(inp,conv_states_all,qkv_mixed,conv_kernel_size-1,conv_channels,il);
    }'''),
        ('''    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);''',
         '''    if (!normalized_qk) {
        q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
        k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);
    }'''),
        ('''    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);''',
         '''    ggml_tensor * conv_output_silu=decoded;
    if (!decoded) {
        auto * conv_output_proper=ggml_ssm_conv(ctx0,conv_input,conv_kernel);
        cb(conv_output_proper,"conv_output_raw",il);
        conv_output_silu=ggml_silu(ctx0,conv_output_proper);
    }'''),
        ('// bad metadata must be catchable:',
         f'#include "{root}/src/dense.inc"\n\n// bad metadata must be catchable:'),
        ('    ggml_tensor * lo = nullptr;\n    ggml_tensor * inject = nullptr;',
         '''    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    bool activated=false;'''),
        ('        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);',
         '''        activated=model.q4_stream && q4_dense(1) && nt==1 && hc==4 && n_lo==256;
        lo_inject = activated ? q4_fuse(ctx0,"q4d_mixer",260,1,{lo_inject})
                              : ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);'''),
        ('    lo = ggml_silu(ctx0, lo);','    if (!activated) lo = ggml_silu(ctx0, lo);'),
        ('    // 2*sigmoid centres the scatter weights',
         '''    if (model.q4_stream && q4_dense(2) && nt==1 && hc==4 && n_embd==2048 &&
        cparams.fused_dsv4_hc_post && il>=0) {
        ggml_tensor * combined;
        if (block_out->op==GGML_OP_ADD && block_out->src[0]->op==GGML_OP_CUSTOM &&
            ggml_nelements(block_out->src[0])==2048 && ggml_nelements(block_out->src[1])==2048) {
            combined=q4_finish(ctx0,block_out->src[0],block_out->src[1],residual,inject);
        } else {
            combined=q4_fuse(ctx0,"q4d_post",2048,4,{block_out,residual,inject});
        }
        cb(combined,"hc_combine",il);
        return combined;
    }

    // 2*sigmoid centres the scatter weights'''),
        ('    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);',
         '''    if (model.q4_stream && q4_dense(128) && weights &&
        input->type==GGML_TYPE_F32 && gate->type==GGML_TYPE_F32 && weights->type==GGML_TYPE_F32 &&
        input->ne[0]==128 && input->ne[1]==32 && ggml_nelements(input)==4096 &&
        ggml_are_same_shape(input,gate) && ggml_nelements(weights)==128 && weights->ne[0]==128 &&
        ggml_is_contiguous(input) && ggml_is_contiguous(weights) && ggml_is_contiguous(gate)) {
        auto * result=q4_fuse(ctx0,"q4d_gate_norm",128,32,{input,weights,gate});
        return q4_norm_params(result,hparams.f_norm_rms_eps,false);
    }
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);'''),
        ('    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);',
         '''    if (model.q4_stream && q4_dense(4) && ggml_nelements(gate)==4096 &&
        ggml_is_contiguous(gate) && ggml_is_contiguous(normalized))
        return q4_fuse(ctx0,"q4d_gate",128,32,{normalized,gate});
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);'''),
        ('        cb(ffn_shexp, "ffn_shexp", il);',
         '''        if (model.q4_stream && q4_dense(64)) {
            const auto & shared=model.layers[il];
            ffn_shexp=q4_shared_swiglu(ctx0,ffn_shexp,cur,shared.ffn_gate_shexp,
                                      shared.ffn_up_shexp,shared.ffn_down_shexp);
        }
        cb(ffn_shexp, "ffn_shexp", il);'''),
        ('        shared_gate = ggml_sigmoid(ctx0, shared_gate);',
         '''        if (model.q4_stream && q4_dense(8) && ggml_nelements(shared_gate)==1 &&
            ggml_nelements(ffn_shexp)==2048) {
            ffn_shexp=q4_fuse(ctx0,"q4d_shared",2048,1,{ffn_shexp,shared_gate});
            if (q4_dense(256)) ffn_shexp->op_params[GGML_INTERNAL_OP_PARAMS]=q4_shared_tag;
        } else {
        shared_gate = ggml_sigmoid(ctx0, shared_gate);'''),
        ('        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);',
         '        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);\n        }'),
        ('    ggml_tensor * beta  = nullptr;\n    ggml_tensor * alpha = nullptr;',
         '''    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    ggml_tensor * paired_ba = nullptr;'''),
        ('        cb(ba, "beta_alpha", il);',
         '''        cb(ba, "beta_alpha", il);
        if (model.q4_stream && q4_dense(16) && num_v_heads==32 && n_seq_tokens==1 && n_seqs==1) {
            paired_ba=q4_fuse(ctx0,"q4d_delta",64,1,{ba,model.layers[il].ssm_dt,model.layers[il].ssm_a});
        }'''),
        ('    beta = ggml_sigmoid(ctx0, beta);',
         '''    ggml_tensor * gate=nullptr;
    if (paired_ba) {
        beta=ggml_view_4d(ctx0,paired_ba,1,32,1,1,4,128,128,0);
        gate=ggml_view_4d(ctx0,paired_ba,1,32,1,1,4,128,128,128);
    } else {
    beta = ggml_sigmoid(ctx0, beta);'''),
        ('    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);',
         '    gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);'),
        ('    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);',
         '    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);\n    }')
    ]


def dense_metal(root,source,patch):
    file='ggml/src/ggml-metal/kernels/unary.metal'
    old=source(file)
    patch(file,[(old,old+'\n'+(root/'kernels/dense.metal').read_text())])
    marker='        case GGML_OP_DSV4_HC_COMB:'
    patch('ggml/src/ggml-metal/ggml-metal-ops.cpp',[
        ('    auto pipeline = ggml_metal_library_get_pipeline_mul_mv(lib, op);',
         '''    auto pipeline = ggml_metal_library_get_pipeline_mul_mv(lib, op);
    if (auto * t=q4_prof()) {
        auto * c=q4_continuation();
        auto type=op->src[0]->type;
        if (pipeline.nr1==2 && op->src[1]->ne[1]>1 &&
            (type==GGML_TYPE_Q4_K || type==GGML_TYPE_Q5_K ||
             type==GGML_TYPE_Q6_K || type==GGML_TYPE_Q8_0)) ++t->paired_dense;
        if (type==GGML_TYPE_Q4_K && pipeline.nr0==8) {
            ++(c->recording ? c->quad_mixers : t->quad_mixers);
        } else if (pipeline.nr0==4 && (type==GGML_TYPE_Q4_K || type==GGML_TYPE_Q5_K ||
                                       type==GGML_TYPE_Q6_K || type==GGML_TYPE_Q8_0)) {
            ++(c->recording ? c->tiled_dense : t->tiled_dense);
        }
    }'''),
        ('#include "ggml-metal-ops.h"',f'#include "{root}/src/profile.h"\n#include "ggml-metal-ops.h"'),
        (marker+'\n        case GGML_OP_DSV4_HC_PRE:',
         f'#include "{root}/src/dense_encode.inc"\n'+marker+'\n        case GGML_OP_DSV4_HC_PRE:')])
