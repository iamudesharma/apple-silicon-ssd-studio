// Compare the 128-wide decode fusions with the exact previous Metal graphs.
#include "profile.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <random>
#include <vector>
#include <stdexcept>
#include "../src/dense.inc"

int main() try {
    setenv("Q4_PROFILE","1",1);
    auto gpu=ggml_backend_metal_init();
    if (!gpu) throw std::runtime_error("no Metal GPU");
    auto ctx=ggml_init({4*1024*1024,nullptr,true});
    auto input=[&](int width,int n=1) { return ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,n); };
    auto * history=input(3*8192), *x=input(8192), *filter=input(4,8192);
    auto * state=input(128,32), *w=input(128), *z=input(128,32);
    constexpr float eps=1.e-6f;
    auto base=ggml_new_graph(ctx), fused=ggml_new_graph(ctx);
    auto old=q4_fuse(ctx,"q4d_conv",8192,4,{history,x,filter});
    auto norm=[&](int offset){
        auto view=ggml_view_2d(ctx,old,128,16,128*4,offset*4);
        return ggml_scale(ctx,ggml_rms_norm(ctx,view,eps/128.f),1.f/std::sqrt(128.f));
    };
    auto *q=norm(0), *k=norm(2048);
    auto *weighted=ggml_mul(ctx,ggml_rms_norm(ctx,state,eps),w);
    auto *gate=q4_fuse(ctx,"q4d_gate",128,32,{weighted,z});
    for (auto *t:{q,k,gate}) ggml_build_forward_expand(base,t);
    auto *newconv=q4_norm_params(q4_fuse(ctx,"q4d_conv_norm",8192,4,{history,x,filter}),eps,true);
    auto *newgate=q4_norm_params(q4_fuse(ctx,"q4d_gate_norm",128,32,{state,w,z}),eps,false);
    for (auto *t:{newconv,newgate}) ggml_build_forward_expand(fused,t);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,gpu);
    if (!buf) throw std::bad_alloc();
    std::mt19937 rng(42);
    std::vector<float> scratch(32768),a(32768),b(32768);
    int changed[4]={};
    double ms[2]={};
    unsigned dispatches[2]={};
    constexpr int rounds=64;
    for (int i=0;i<rounds+4;++i) {
        for (auto *t:{history,x,filter,state,w,z}) {
            float range=i==0?0.f:i%3==0?0.001f:i%3==1?1.f:3.f;
            for (int j=0;j<ggml_nelements(t);++j) scratch[j]=std::uniform_real_distribution<float>(-range,range)(rng);
            if (t==z && i<4) std::fill(scratch.begin(),scratch.end(),0.f);
            ggml_backend_tensor_set(t,scratch.data(),0,ggml_nbytes(t));
        }
        for (int j=0;j<2;++j) {
            int idx=(i+j)%2;
            auto *trace=q4_prof();
            *trace={};
            if (ggml_backend_graph_compute(gpu,idx?fused:base)!=GGML_STATUS_SUCCESS)
                throw std::runtime_error("compute failed");
            if(i>=4) ms[idx]+=trace->graph_gpu/rounds;
            dispatches[idx]=trace->dispatches;
        }
        auto compare=[&](int idx,ggml_tensor *left,ggml_tensor *right,int off,int count) {
            ggml_backend_tensor_get(left,a.data(),left==old?off*4:0,count*4);
            ggml_backend_tensor_get(right,b.data(),off*4,count*4);
            for(int j=0;j<count;++j) if (!std::isfinite(a[j]) || std::memcmp(&a[j],&b[j],4)) {
                if(!changed[idx]++) std::fprintf(stderr,"part %d first difference %d %d %a %a\n",idx,i,j,a[j],b[j]);
            }
        };
        compare(0,q,newconv,0,2048);
        compare(1,k,newconv,2048,2048);
        compare(2,old,newconv,4096,32768-4096);
        compare(3,gate,newgate,0,4096);
    }
    std::printf("{\"changed\":[%d,%d,%d,%d],\"checked\":%d,\"dispatches\":[%u,%u],\"mean_gpu_ms\":[%.7f,%.7f]}\n",
        changed[0],changed[1],changed[2],changed[3],(rounds+4)*36864,dispatches[0],dispatches[1],ms[0],ms[1]);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(gpu);
    return changed[0] || changed[1] || changed[2] || changed[3] || dispatches[0]!=5 || dispatches[1]!=2;
} catch(const std::exception & e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 2;
}
