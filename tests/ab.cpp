// Interleave back-to-back warm runs of the two Metal implementations with
// identical real packed bytes. One layer resides in each backend at a time.
#include "engine.hpp"
#include "profile.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace q4;
using Clock = std::chrono::steady_clock;

int main(int argc,char ** argv) try {
    bool down=argc==3 && !std::strcmp(argv[2],"--down");
    bool project=argc==3 && !std::strcmp(argv[2],"--project");
    if (argc!=2 && !down && !project) throw std::runtime_error("usage: q4-ab first-shard.gguf [--down|--project]");
    if (project) setenv("Q4_PROFILE","1",1);
    ggml_cpu_init();
    ggml_context * ctx=nullptr;
    auto meta=gguf_init_from_file(argv[1],{true,&ctx});
    auto file=std::fopen(argv[1],"rb");
    if (!meta || !ctx || !file) throw std::runtime_error("invalid GGUF");
    auto tensor = [&](const std::string & name) {
        auto id=gguf_find_tensor(meta,name.c_str());
        auto t=ggml_get_tensor(ctx,name.c_str());
        if (id<0 || !t || t->ne[2]!=256 || t->ne[3]!=1 || t->ne[0]*t->ne[1]!=2048*512)
            throw std::runtime_error("bad tensor");
        return Tensor{fileno(file),gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,id),
                      t->type,unsigned(t->ne[0]),unsigned(t->ne[1])};
    };
    unsetenv("Q4_PARALLEL");
    unsetenv("Q4_VECTOR_IQ");
    if (project) unsetenv("Q4_PROJECT");
    else if (!down) setenv("Q4_VECTOR_IQ","0",1);
    auto a=metal();
    if (project) setenv("Q4_PROJECT","1",1);
    else if (down) setenv("Q4_PARALLEL","1",1);
    else setenv("Q4_VECTOR_IQ","1",1);
    auto b=metal();
    Scores w{.25f,.22f,.13f,.11f,.1f,.09f,.06f,.04f};
    float x[2048],y[2][2048];
    for (int j=0;j<2048;++j) x[j]=std::sin(j*1.f);
    for (int il : {0,28,36}) {
        auto name="blk."+std::to_string(il)+".ffn_";
        Layer l{tensor(name+"gate_exps.weight"),tensor(name+"up_exps.weight"),tensor(name+"down_exps.weight")};
        if (l.gate.cols!=2048 || l.up.cols!=2048 || l.down.cols!=512)
            throw std::runtime_error("bad dimensions");
        std::unique_ptr<Memory> owner[K];
        Group slots;
        for (unsigned e=0;e<K;++e) {
            owner[e]=a->allocate(l.bytes());
            slots[e]=owner[e].get();
            auto pos=slots[e]->data;
            for (auto t : {l.gate,l.up,l.down}) {
                if (fseeko(file,t.offset+e*t.bytes(),SEEK_SET) || fread(pos,t.bytes(),1,file)!=1)
                    throw std::runtime_error("read failed");
                pos+=t.bytes();
            }
        }
        a->prepare(l);
        b->prepare(l);
        std::vector<double> ms[2];
        if (project) {
            // Each pair uses the same activations and weights, alternating
            // which implementation executes first. Record GPU time only.
            for (int r=0;r<68;++r) {
                for (int j=0;j<2048;++j) x[j]=std::sin(j*1.0f+.163f*r);
                for (int phase=0;phase<2;++phase) {
                    int idx=(r+phase)%2;
                    auto * trace=q4_prof();
                    *trace={};
                    (idx ? b : a)->run(l,slots,x,w,y[idx]);
                    if (!(trace->moe_gpu>0)) throw std::runtime_error("no GPU time");
                    if (r>=4) ms[idx].push_back(trace->moe_gpu);
                }
                for (int j=0;j<2048;++j) {
                    if (!std::isfinite(y[0][j]) || memcmp(&y[0][j],&y[1][j],sizeof(float))) {
                        std::fprintf(stderr,"layer %d trial %d row %d old %a new %a\n",il,r,j,y[0][j],y[1][j]);
                        throw std::runtime_error("projection changed output");
                    }
                }
            }
            for (auto & v:ms) std::sort(v.begin(),v.end());
            printf("{\"layer\":%d,\"outputs_checked\":139264,\"samples_each\":64,\"old_gpu_ms\":%.7f,\"new_gpu_ms\":%.7f,\"bitwise_equal\":true}\n",
                   il,(ms[0][31]+ms[0][32])*.5,(ms[1][31]+ms[1][32])*.5);
            fflush(stdout);
            continue;
        }
        double gpu[2]={};
        for(int i=0;i<52;++i) {
            int idx=(i%4==0 || i%4==3) ? 0 : 1;
            auto * trace=q4_prof();
            if (trace) *trace={};
            auto start=Clock::now();
            (idx ? b : a)->run(l,slots,x,w,y[idx]);
            if (i>=4 && trace) gpu[idx]+=trace->moe_gpu/24;
            if (i>=4) ms[idx].push_back(std::chrono::duration<double,std::milli>(Clock::now()-start).count());
        }
        double sum=0,sq=0;
        for(int j=0;j<2048;++j) {
            sum+=std::pow(double(y[0][j])-y[1][j],2);
            sq+=double(y[0][j])*y[0][j];
        }
        if (!(sum<1e-7*sq)) throw std::runtime_error("vector parity failed");
        for(auto & v : ms) std::sort(v.begin(),v.end());
        if (down) {
            printf("{\"layer\":%d,\"serial_ms\":%.7f,\"parallel_ms\":%.7f,\"gpu_serial_ms\":%.7f,\"gpu_parallel_ms\":%.7f,\"relative_l2\":%.9g}\n",
                   il,(ms[0][11]+ms[0][12])*.5,(ms[1][11]+ms[1][12])*.5,gpu[0],gpu[1],std::sqrt(sum/sq));
            continue;
        }
        printf("{\"layer\":%d,\"samples_each\":24,\"generic_median_ms\":%.7f,\"vector_median_ms\":%.7f,\"relative_l2\":%.9g}\n",
               il,(ms[0][11]+ms[0][12])*.5,(ms[1][11]+ms[1][12])*.5,std::sqrt(sum/sq));
    }
    fclose(file);
    gguf_free(meta);
    ggml_free(ctx);
} catch(const std::exception & e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
