#include <cmath>
#include <cstring>

// Only create these internal ops in the pinned single-sequence decode graph.
// The original graph is retained for the CPU, prefill and other layouts.
static bool q4_dense(int bit) {
    const char * option=std::getenv("Q4_DENSE");
    return option && (std::atoi(option)&bit);
}
// Match the built expression to leave adapters, bias and other layouts
// untouched. The down projection keeps its original graph weight.
static ggml_tensor * q4_shared_swiglu(ggml_context * ctx,ggml_tensor * out,ggml_tensor * x,
                                     ggml_tensor * gate,ggml_tensor * up,ggml_tensor * down) {
    if (out->op!=GGML_OP_MUL_MAT || out->src[0]!=down || x->type!=GGML_TYPE_F32 ||
        ggml_nelements(x)!=2048 || !ggml_is_contiguous(x)) return out;
    auto * act=out->src[1];
    if (act->op!=GGML_OP_GLU || ggml_get_glu_op(act)!=GGML_GLU_OP_SWIGLU) return out;
    ggml_tensor * inputs[]={gate,up,x};
    for (int j=0;j<2;++j) {
        auto * mm=act->src[j];
        auto * w=inputs[j];
        if (!mm || !w || mm->op!=GGML_OP_MUL_MAT || mm->src[0]!=w || mm->src[1]!=x ||
            w->type!=GGML_TYPE_Q8_0 || w->ne[0]!=2048 || w->ne[1]!=512 ||
            ggml_nelements(w)!=2048*512 || !ggml_is_contiguous(w)) return out;
    }
    auto * hidden=ggml_custom_4d(ctx,GGML_TYPE_F32,512,1,1,1,inputs,3,nullptr,1,
                                const_cast<char *>("q4d_swiglu"));
    return ggml_mul_mat(ctx,down,hidden);
}
static ggml_tensor * q4_fuse(ggml_context * ctx,const char * name,int width,int rows,
                              std::initializer_list<ggml_tensor *> sources) {
    ggml_tensor * inputs[GGML_MAX_SRC]={};
    int n=0;
    for (auto * t:sources) {
        GGML_ASSERT(t && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t));
        inputs[n++]=t;
    }
    return ggml_custom_4d(ctx,GGML_TYPE_F32,width,rows,1,1,inputs,n,nullptr,1,const_cast<char *>(name));
}

// The two 128-wide normalizations take their constants from the graph.
// Match build_gdn_l2_norm's host FP32 operations for Q and K.
static ggml_tensor * q4_norm_params(ggml_tensor * op,float eps,bool qk) {
    const float params[]={qk ? eps/128.f : eps,qk ? 1.f/std::sqrt(128.f) : 1.f};
    static_assert(sizeof(params)+GGML_INTERNAL_OP_PARAMS*sizeof(int32_t)<=GGML_MAX_OP_PARAMS);
    std::memcpy(op->op_params+GGML_INTERNAL_OP_PARAMS,params,sizeof(params));
    return op;
}

// Only q4d_shared nodes created by this graph can match the projection.
static constexpr int32_t q4_shared_tag=0x51445348;
static ggml_tensor * q4_finish(ggml_context * ctx,ggml_tensor * routed,ggml_tensor * shared,
                                ggml_tensor * residual,ggml_tensor * inject) {
    if (shared->op==GGML_OP_CUSTOM && shared->op_params[GGML_INTERNAL_OP_PARAMS]==q4_shared_tag) {
        auto * down=shared->src[0];
        auto * gate=shared->src[1];
        if (down->op==GGML_OP_MUL_MAT) {
            auto * weights=down->src[0], * hidden=down->src[1];
            if (weights->type==GGML_TYPE_Q8_0 && weights->ne[0]==512 && weights->ne[1]==2048 &&
                ggml_nelements(weights)==512*2048 && ggml_is_contiguous(weights) &&
                hidden->type==GGML_TYPE_F32 && ggml_nelements(hidden)==512 && ggml_is_contiguous(hidden) &&
                ggml_is_contiguous(routed) && ggml_is_contiguous(residual) && ggml_is_contiguous(inject)) {
                ggml_tensor * inputs[]={routed,weights,hidden,gate,residual,inject};
                return ggml_custom_4d(ctx,GGML_TYPE_F32,2048,4,1,1,inputs,6,nullptr,1,
                                      const_cast<char *>("q4d_finish"));
            }
        }
    }
    return q4_fuse(ctx,"q4d_ffn",2048,4,{routed,shared,residual,inject});
}
