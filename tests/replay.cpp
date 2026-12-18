// An isolated 40-layer warm/cold experiment. Use the real packed experts,
// deterministic random routing and synthetic activations, with no language
// decoding. The hot pass is deliberately a best case with 100% reuse.
#include "engine.hpp"
#include "ggml-cpu.h"
#include "gguf.h"
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q4;
using Clock = std::chrono::steady_clock;

int main(int argc,char ** argv) try {
    if (argc!=2) throw std::runtime_error("usage: q4-replay first-shard.gguf");
    ggml_cpu_init();
    ggml_context * ctx=nullptr;
    auto meta=gguf_init_from_file(argv[1],{true,&ctx});
    if (!meta || !ctx) throw std::runtime_error("invalid GGUF");
    int fd=open(argv[1],O_RDONLY);
    if (fd<0) throw std::runtime_error("open failed");
    auto get = [&](const std::string & name, int depth) {
        int64_t id=gguf_find_tensor(meta,name.c_str());
        auto t=ggml_get_tensor(ctx,name.c_str());
        if (id<0 || !t || t->ne[2]!=depth || t->ne[3]!=1)
            throw std::runtime_error("unexpected tensor "+name);
        return Tensor{fd,gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,id),
                      t->type,unsigned(t->ne[0]),unsigned(t->ne[1])};
    };
    auto rowTable=get("token_embd.weight",1); // no embedding reads in this test
    std::vector<Layer> layers;
    std::vector<Route> selected;
    std::mt19937 rand(417);
    int ids[256];
    size_t total=0;
    for (int l=0;l<40;++l) {
        auto prefix="blk."+std::to_string(l)+".ffn_";
        Layer layer{get(prefix+"gate_exps.weight",256),get(prefix+"up_exps.weight",256),
                    get(prefix+"down_exps.weight",256)};
        if (layer.gate.cols!=2048 || layer.gate.rows!=512) throw std::runtime_error("bad MoE shape");
        total+=layer.bytes()*K;
        layers.push_back(layer);
        std::iota(ids,ids+256,0);
        std::shuffle(ids,ids+256,rand);
        Route r;
        std::copy_n(ids,K,r.data());
        selected.push_back(r);
    }
    gguf_free(meta);
    ggml_free(ctx);
    float x[2048],out[2048],ref[2048];
    for (auto & f : x) f=std::uniform_real_distribution<float>(-0.3f,0.3f)(rand);
    Scores weights{.25f,.22f,.13f,.11f,.1f,.09f,.06f,.04f};
    auto c=Config::environment();
    c.cache=384*MiB;
    c.predict=0;
    c.gpu=true;
    Engine e(c,layers,rowTable,256);
    c.gpu=false;
    c.cache=24*MiB;
    Engine cpuEngine(c,layers,rowTable,256);
    close(fd);
    double worst=0;
    for (int pass=0;pass<3;++pass) {
        auto before=e.stats();
        auto start=Clock::now();
        for (unsigned i=0;i<layers.size();++i) {
            e.moe(i,selected[i],weights,x,out);
            if (pass==2) {
                cpuEngine.moe(i,selected[i],weights,x,ref);
                double sum=0,sq=0;
                for (int j=0;j<2048;++j) {
                    sum+=std::pow(double(out[j])-ref[j],2);
                    sq+=double(ref[j])*ref[j];
                }
                if (!std::isfinite(sum) || !(sq>0)) throw std::runtime_error("degenerate real weights");
                worst=std::max(worst,std::sqrt(sum/sq));
            }
        }
        double wall=std::chrono::duration<double>(Clock::now()-start).count();
        auto s=e.stats();
        if (pass==2) break;
        if (pass==0 && (s.expertBytes!=total || s.requests!=320))
            throw std::runtime_error("incomplete route");
        std::cout<<"{\"pass\":"<<pass<<",\"readers\":"<<c.threads<<",\"seconds\":"<<wall
                 <<",\"logical_bytes\":"<<s.expertBytes-before.expertBytes
                 <<",\"ready_hits\":"<<s.hits-before.hits
                 <<",\"read_wait_s\":"<<s.waitSeconds-before.waitSeconds
                 <<",\"compute_s\":"<<s.computeSeconds-before.computeSeconds
                 <<",\"io_busy_s\":"<<s.ioSeconds-before.ioSeconds
                 <<",\"peak_footprint\":"<<s.peakFootprint
                 <<",\"swapout_pages\":"<<s.swapouts<<"}\n";
    }
    std::cout<<"{\"moe_layers\":40,\"max_relative_l2\":"<<worst<<"}\n";
    return worst<5e-4 ? 0 : 2;
} catch (const std::exception & e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
