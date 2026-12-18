#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

// Exercise the actual graph dispatch and its state layout, independently
// of the isolated step test. Includes Q/K broadcast from 16 to 32 heads.
std::vector<float> run(ggml_backend_t backend,int n,bool padded,int32_t accepted,bool keep) {
    auto ctx = ggml_init({2*1024*1024,nullptr,true});
    auto tensor = [&](int d, int h, int t) {
        return ggml_new_tensor_4d(ctx,GGML_TYPE_F32,d,h,t,1);
    };
    auto keys = [&](int tokens) {
        if (!padded) return tensor(128,16,tokens);
        constexpr int stride=128*16+1;
        auto storage=tensor(stride,1,tokens);
        return ggml_view_4d(ctx,storage,128,16,tokens,1,128*sizeof(float),
                            stride*sizeof(float),tokens*stride*sizeof(float),0);
    };
    auto q=keys(n), k=keys(n), v=tensor(128,32,n);
    auto g=tensor(1,32,n), beta=tensor(1,32,n), state=tensor(128,128,32);
    constexpr int pending=6;
    auto pk=accepted<0 ? nullptr : keys(pending);
    auto pv=accepted<0 ? nullptr : tensor(128,32,pending);
    auto pgb=accepted<0 ? nullptr : tensor(1,32,2*pending);
    auto rep=accepted<0 ? nullptr : ggml_new_tensor_1d(ctx,GGML_TYPE_I32,1);
    auto delta = ggml_gated_delta_net_ext(ctx,q,k,v,g,beta,state,pk,pv,pgb,rep,keep);
    if (!ggml_backend_supports_op(backend,delta)) throw std::runtime_error("GDN unsupported");
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,delta);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx,backend);
    if (!buffer) throw std::bad_alloc();
    std::mt19937 gen(245);
    std::uniform_real_distribution<float> rand(-0.14f,0.14f);
    if (rep) ggml_backend_tensor_set(rep,&accepted,0,sizeof(accepted));
    for (auto t : {q,k,v,g,beta,state,pk,pv,pgb}) {
        if (!t) continue;
        std::vector<float> data(ggml_nbytes(t)/sizeof(float));
        for (auto & f : data) {
            f = rand(gen);
            if (t==g) f-=0.17f;
            if (t==beta) f+=0.4f;
        }
        if (t==pgb) {
            for (size_t i=0;i<data.size();++i) data[i]+=i<data.size()/2 ? -0.17f : 0.4f;
        }
        ggml_backend_tensor_set(t,data.data(),0,ggml_nbytes(t));
    }
    if (ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)
        throw std::runtime_error("GDN graph failed");
    std::vector<float> output(ggml_nelements(delta));
    ggml_backend_tensor_get(delta,output.data(),0,ggml_nbytes(delta));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return output;
}

int main() try {
    auto cpu = ggml_backend_cpu_init(), gpu = ggml_backend_metal_init();
    if (!cpu || !gpu) throw std::runtime_error("CPU and Metal required");
    auto compare=[&](int n,bool padded,int32_t accepted,bool keep) {
        auto ref=run(cpu,n,padded,accepted,keep), actual=run(gpu,n,padded,accepted,keep);
        double maxErr=0;
        for (size_t i=0;i<ref.size();++i) {
            double error = std::abs(double(ref[i])-actual.at(i));
            if (!std::isfinite(error)) throw std::runtime_error("nonfinite state");
            maxErr = std::max(maxErr,error);
        }
        std::printf("{\"tokens\":%d,\"heads\":32,\"values\":%zu,\"max_abs\":%.9g,"
                    "\"padded\":%d,\"replay\":%d,\"keep\":%d}\n",n,ref.size(),maxErr,padded,accepted,keep);
        if (maxErr>2e-5) throw std::runtime_error("GDN graph parity failed");
    };
    for (int n : {1,17,64}) compare(n,false,-1,false);
    compare(5,true,-1,false);
    // Compare both the scores and the full rollback state against the CPU.
    for (int replay : {0,3,6})
        for (bool keep : {false,true}) compare(5,false,replay,keep);
    compare(5,true,3,true);
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
} catch (const std::exception & e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
