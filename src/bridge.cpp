#include "engine.hpp"
#include "profile.h"
#include "llama-model-loader.h"
#include "llama-model.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace q4 {
std::shared_ptr<Engine> attach(llama_model_loader & ml, unsigned count, unsigned dim,
                               unsigned ff, unsigned n, unsigned k, unsigned headDim) {
    if (ml.no_alloc || ml.use_mmap || ml.load_mtp || ml.use_direct_io)
        throw std::runtime_error("streaming requires --fit off --load-mode none and no embedded MTP network");
    if (k!=K || n!=256 || count!=40 || dim!=2048 || ff!=512 || headDim!=128)
        throw std::runtime_error("expected the full Qwen4-35B-A3B text trunk and Engram");
    Config c = Config::environment();
    std::vector<Layer> layers;
    size_t streamed = 0;
    auto tensor = [&](const std::string & name, unsigned width, unsigned height, unsigned depth) {
        auto w = ml.get_weight(name.c_str());
        if (!w) throw std::runtime_error("missing streaming tensor "+name);
        auto t = w->tensor;
        if (t->ne[0]!=width || (height && t->ne[1]!=height) || t->ne[2]!=depth ||
            t->ne[3]!=1 || t->ne[1]>INT32_MAX || !ggml_is_contiguous(t))
            throw std::runtime_error("invalid streaming tensor "+name);
        streamed += ggml_nbytes(t);
        return Tensor{ml.files.at(w->idx)->file_id(),w->offs,t->type,width,unsigned(t->ne[1])};
    };
    auto tokens = tensor("token_embd.weight",dim,248320,1);
    auto ple = tensor("per_layer_token_embd.weight",headDim,160003584,1);
    for (unsigned i=0; i<count; ++i) {
        auto prefix = std::string("blk.")+std::to_string(i)+".ffn_";
        layers.push_back({tensor(prefix+"gate_exps.weight",dim,ff,n),
                          tensor(prefix+"up_exps.weight",dim,ff,n),
                          tensor(prefix+"down_exps.weight",ff,dim,n)});
    }
    // MTP-only tensors are not part of the normal text decoder.
    size_t draft = 0;
    for (auto & [name,w] : ml.weights_map)
        if (name.rfind("blk.40.",0)==0) draft += ggml_nbytes(w.tensor);
    if (ml.n_bytes < draft + streamed) throw std::runtime_error("inconsistent GGUF sizes");
    c.dense = ml.n_bytes - streamed - draft;
    std::fprintf(stderr,"q4: %zu MiB dense, %zu MiB on SSD, %zu MiB total budget, %s\n"
                        "q4: expert and embedding tensors skipped by the dense loader are read by the SSD engine\n",
                 c.dense/MiB,streamed/MiB,c.budget/MiB,c.gpu?"Metal":"CPU");
    return std::make_shared<Engine>(c,std::move(layers),ple,n,tokens);
}
namespace {
// ggml custom ops have no error return. Terminate the isolated inference worker
// on I/O, GPU or memory failure rather than emitting a partial expert sum.
[[noreturn]] void fail(const std::exception & e) {
    std::fprintf(stderr,"q4: inference stopped: %s\n",e.what());
    std::fflush(stderr);
    std::_Exit(70);
}

void runRouted(ggml_tensor *,int,int,void *);
int plan(q4_chain * c,void * data,int completed) {
    auto & n=*static_cast<Engine::Node *>(data);
    try {
        return n.engine->continuation(*c,n.layer,completed);
    } catch (const std::exception & e) { fail(e); }
}
template<bool Tokens> void runLookup(ggml_tensor * y,int ith,int,void * data) {
    if (ith) return;
    try {
        auto * ids = y->src[0];
        if (Tokens) {
            auto * c=q4_continuation();
            *c={};
            if (ggml_nelements(ids)==1 && std::getenv("Q4_PAIR")) {
                c->plan=&plan;
                c->routed=&runRouted;
            }
        }
        static_cast<Engine *>(data)->gather(static_cast<int32_t *>(ids->data),
                ggml_nelements(ids),static_cast<float *>(y->data),Tokens);
    } catch (const std::exception & e) { fail(e); }
}
void runRouted(ggml_tensor * y,int ith,int,void * data) {
    if (ith) return;
    try {
        auto & node = *static_cast<Engine::Node *>(data);
        auto & engine = *node.engine;
        auto ids = static_cast<const int32_t *>(y->src[1]->data);
        auto scores = static_cast<const float *>(y->src[2]->data);
        auto x = static_cast<const float *>(y->src[0]->data);
        auto out = static_cast<float *>(y->data);
        const bool planned=y->ne[1]>1 && y->ne[1]<=PromptDepth &&
            engine.tryPlan(node.layer,ids,scores,x,out,size_t(y->ne[1]));
        for (int64_t t=0; !planned && t<y->ne[1]; ++t) {
            Route r, next;
            Scores weights;
            std::memcpy(r.data(),ids+t*K,sizeof(r));
            std::memcpy(weights.data(),scores+t*K,sizeof(weights));
            if (t+1<y->ne[1]) std::memcpy(next.data(),ids+(t+1)*K,sizeof(next));
            size_t remaining=size_t(y->ne[1]-t-1);
            engine.moe(node.layer,r,weights,x+t*y->ne[0],out+t*y->ne[0],
                       remaining?&next:nullptr,y->ne[1]>1,
                       remaining>1?ids+(t+2)*K:nullptr,remaining>1?remaining-1:0);
        }
        if (node.layer+1==engine.nodes.size() && std::getenv("Q4_STATS"))
            std::fprintf(stderr,"q4_stats %s\n",engine.stats().json().c_str());
    } catch (const std::exception & e) { fail(e); }
}
ggml_tensor * contiguous(ggml_context * ctx, ggml_tensor * x) {
    return ggml_is_contiguous(x) ? x : ggml_cont(ctx,x);
}
} // namespace

ggml_tensor * lookup(Engine & e,ggml_context * ctx,ggml_tensor * ids,bool tokens) {
    if (ids->type!=GGML_TYPE_I32 || !ggml_is_contiguous(ids))
        throw std::runtime_error("invalid PLE ids");
    return ggml_custom_4d(ctx,GGML_TYPE_F32,tokens?e.tokenDim:e.headDim,ggml_nelements(ids),1,1,
                          &ids,1,tokens?runLookup<true>:runLookup<false>,1,&e);
}
ggml_tensor * routed(Engine & e,ggml_context * ctx,int il,ggml_tensor * x,
                     ggml_tensor * ids,ggml_tensor * weights) {
    if (x->type!=GGML_TYPE_F32 || ids->type!=GGML_TYPE_I32 || weights->type!=GGML_TYPE_F32 ||
        x->ne[0]!=2048 || x->ne[2]!=1 || x->ne[3]!=1 ||
        ggml_nelements(ids)!=K*x->ne[1] || ggml_nelements(weights)!=ggml_nelements(ids))
        throw std::runtime_error("unexpected Qwen4 router shape");
    ggml_tensor * args[] = {contiguous(ctx,x),contiguous(ctx,ids),contiguous(ctx,weights)};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,x->ne[0],x->ne[1],1,1,args,3,runRouted,1,&e.nodes.at(il));
}
} // namespace q4

void q4_idle_pressure(llama_model * model) {
    if (!model || !model->q4_stream) return;
    try {
        model->q4_stream->idle();
    } catch (const std::exception & e) {
        std::fprintf(stderr,"q4: idle pressure check failed: %s\n",e.what());
    }
}
