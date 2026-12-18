#include "engine.hpp"
#include "ggml-cpu.h"
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace q4;
void checkContinuations(const std::vector<Layer> & layers);
using Clock = std::chrono::steady_clock;
void require(bool ok,const char * what) {
    if (!ok) throw std::runtime_error(what);
}
template<class F> void mustThrow(F f) {
    try { f(); } catch (const std::exception &) { return; }
    throw std::runtime_error("expected error");
}

// Small, deterministic, structurally valid GGML blocks. No model download.
struct Fixture {
    FILE * f = tmpfile();
    std::mt19937 gen{74};
    int fd;
    Fixture() {
        require(f,"tmpfile failed");
        fd = fileno(f);
        require(!fcntl(fd,F_NOCACHE,1),"cannot disable file cache");
    }
    ~Fixture() { fclose(f); }
    Tensor tensor(ggml_type type,unsigned cols,unsigned rows,unsigned count) {
        Tensor t{fd,uint64_t(ftello(f)),type,cols,rows};
        std::vector<uint8_t> bytes(t.bytes());
        for (unsigned e=0;e<count;++e) {
            for (auto & b : bytes) b = uint8_t(gen());
            ggml_fp16_t d = ggml_fp32_to_fp16(type == GGML_TYPE_IQ4_NL ? 0.0005f : 0.003f);
            for (size_t pos=0; pos<bytes.size(); pos+=ggml_type_size(type))
                std::memcpy(bytes.data()+pos,&d,2);
            require(fwrite(bytes.data(),bytes.size(),1,f)==1,"test write failed");
        }
        require(!fflush(f),"flush failed");
        return t;
    }
    Layer layer(unsigned n,ggml_type g,ggml_type d) {
        return {tensor(g,2048,512,n),tensor(g,2048,512,n),tensor(d,512,2048,n)};
    }
};

static double relative(const float * y,const float * ref,int n) {
    double err = 0, sq = 0;
    for (int i=0;i<n;++i) {
        require(std::isfinite(y[i]) && std::isfinite(ref[i]),"nonfinite MoE");
        err += std::pow(double(y[i])-ref[i],2);
        sq += double(ref[i])*ref[i];
    }
    require(sq>1e-14,"degenerate output");
    return std::sqrt(err/sq);
}

// Isolate the truncated file from the main fixture and its pending prefetches.
static void checkReadRecovery(Config c,const Route & route,const Scores & w,const float * x) {
    Fixture file;
    auto matrix=file.tensor(GGML_TYPE_Q8_0,32,32,K);
    Layer layer{matrix,matrix,matrix};
    auto table=matrix;
    table.rows*=K;
    c.gpu=false;
    c.splitReads=true;
    c.predict=0;
    auto shortLayer=layer;
    ++shortLayer.down.offset;
    mustThrow([&]{ Engine truncated(c,{shortLayer},matrix,K); });
    Engine recovering(c,{layer},table,K);
    int32_t row=int32_t(table.rows-1);
    float out[32],expected[32];
    std::fill_n(out,32,71.f);
    const auto last=off_t(table.bytes()-1);
    unsigned char byte;
    require(pread(file.fd,&byte,1,last)==1 && !ftruncate(file.fd,last),"cannot truncate fixture");
    mustThrow([&]{ recovering.gather(&row,1,out); });
    mustThrow([&]{ recovering.moe(0,route,w,x,out); });
    require(!recovering.stats().cache,"failed reads remained in cache");
    require(std::all_of(out,out+32,[](float y){return y==71.f;}),"published incomplete read");
    require(pwrite(file.fd,&byte,1,last)==1,"cannot restore fixture");
    recovering.gather(&row,1,out);
    recovering.moe(0,route,w,x,out);
    Engine clean(c,{layer},table,K);
    clean.moe(0,route,w,x,expected);
    require(!memcmp(out,expected,sizeof(out)) && relative(out,expected,32)==0,"read retry mismatch");
}

int main(int argc,char ** argv) try {
    ggml_cpu_init();
    bool gpu = !(argc>1 && std::string(argv[1])=="--cpu");
    Fixture fixture;
    auto table = fixture.tensor(GGML_TYPE_IQ4_NL,128,2048,1);
    std::vector<Layer> layers = {
        fixture.layer(16,GGML_TYPE_IQ2_XXS,GGML_TYPE_IQ2_XS),
        fixture.layer(16,GGML_TYPE_IQ2_XS,GGML_TYPE_IQ2_S),
        fixture.layer(16,GGML_TYPE_IQ2_S,GGML_TYPE_IQ3_XXS)};
    if (argc>1 && std::string(argv[1])=="--continuation") {
        checkContinuations(layers);
        return 0;
    }
    Config c;
    c.gpu = false; c.budget = 1536*MiB; c.cache = K*((layers.back().bytes()+16383)&~size_t(16383));
    c.predict = 0;
    mustThrow([&]{auto bad=c;bad.cache=MiB;Engine small(bad,layers,table,16);});
    mustThrow([&]{auto bad=c;bad.budget=256*MiB;Engine small(bad,layers,table,16);});
    Engine ref(c,layers,table,16);
    int32_t ids[16] = {0,1,2,3,4,5,6,123,987,12,22,11,2047,9,0,111};
    float ple[2048], raw[128];
    ref.gather(ids,16,ple);
    for (int i=0;i<16;++i) {
        std::vector<uint8_t> bytes(table.rowBytes());
        require(pread(table.fd,bytes.data(),bytes.size(),table.offset+ids[i]*bytes.size())
                ==ssize_t(bytes.size()),"pread PLE");
        expand(table.type,bytes.data(),128,raw);
        require(!memcmp(ple+i*128,raw,sizeof(raw)),"PLE mismatch");
    }
    int32_t bad = 2048;
    mustThrow([&]{ref.gather(&bad,1,ple);});
    Scores w{.31f,.22f,.13f,.10f,.09f,.08f,.05f,.02f};
    Route a{1,0,2,3,4,5,6,7}, b{9,10,11,12,13,14,15,1};
    float x[2048], expected[2048], y[2048];
    for (int i=0;i<2048;++i) x[i]=std::sin(i*.71f);
    auto cold = Clock::now();
    ref.moe(0,a,w,x,expected);
    auto cpuSeconds = std::chrono::duration<double>(Clock::now()-cold).count();
    ref.moe(0,a,w,x,y);
    require(!memcmp(y,expected,sizeof(y)) && ref.stats().hits==8,"hot cache mismatch");
    ref.trim(8);
    ref.moe(0,b,w,x,y);
    require(ref.stats().hits==9 && ref.stats().evictions>=7,"LRU pinning failed");
    Route invalid = a;
    invalid.back() = 16;
    mustThrow([&]{ ref.moe(0,invalid,w,x,y); });
    ref.moe(0,a,w,x,y);
    require(!memcmp(y,expected,sizeof(y)),"retry after invalid route changed output");
    checkReadRecovery(c,a,w,x);
    c.gpu = gpu;
    c.predict = 2;
    c.cache = 12*MiB;
    Engine e(c,layers,table,16);
    double maxError = 0;
    for (unsigned l=0;l<layers.size();++l) {
        ref.moe(l,a,w,x,expected);
        e.moe(l,a,w,x,y,&b);
        maxError = std::max(maxError,relative(y,expected,2048));
        ref.moe(l,b,w,x,expected);
        e.moe(l,b,w,x,y);
        maxError = std::max(maxError,relative(y,expected,2048));
    }
    require(maxError<0.0005,"MoE parity failed");
    require(e.stats().useful>=2,"no predictive reads consumed");
    // Exercise an entire prompt queue, a repeated route within it and a
    // short tail. Use distinct inputs to expose premature output reuse.
    {
        Config fast=c;
        fast.splitReads=true;
        fast.pipeline=true;
        fast.compact=true;
        fast.cache=96*MiB;
        fast.predict=K;
        Engine pipe(fast,layers,table,16);
        const Route routes[]={a,b,b,a,b,a};
        float actual[6][2048],wanted[6][2048],input[2048];
        for (int t=0;t<6;++t) {
            for (int i=0;i<2048;++i) input[i]=x[i]*(1.0f+.05f*t);
            ref.moe(0,routes[t],w,input,wanted[t]);
            pipe.moe(0,routes[t],w,input,actual[t],t<5?&routes[t+1]:nullptr,true);
        }
        for (int t=0;t<6;++t)
            require(relative(actual[t],wanted[t],2048)<0.0005,"queued output mismatch");
        pipe.trim(K);
        pipe.moe(1,a,w,x,y,&b,true);
        pipe.moe(1,b,w,x,y,nullptr,true);
        ref.moe(1,b,w,x,expected);
        require(relative(y,expected,2048)<0.0005,"small cache fallback mismatch");
        auto stats=pipe.stats();
        require(stats.pipelined==(gpu?6u:0u) && stats.requests==8*K,"queue depth or fallback failed");
        if (gpu) {
            // A failed middle row must cancel the outstanding GPU work
            // without copying to a caller's old destination on retry.
            pipe.trim(96);
            std::fill_n(actual[0],2048,73.f);
            pipe.moe(0,a,w,x,actual[0],&b,true);
            mustThrow([&]{ pipe.moe(0,invalid,w,x,actual[1],nullptr,true); });
            pipe.moe(0,a,w,x,actual[1],nullptr,true);
            require(std::all_of(actual[0],actual[0]+2048,[](float y){return y==73.f;}),
                    "cancelled prompt wrote stale output");
            require(relative(actual[1],wanted[0],2048)<0.0005,"prompt retry changed output");
        }
    }
    auto delta = gpu ? checkDelta() : 0;
    require(delta<1e-5,"Gated DeltaNet parity failed");
    auto start = Clock::now();
    for (unsigned i=0;i<120;++i) {
        e.moe(i%3,i%2?a:b,w,x,y);
        e.gather(ids,16,ple);
    }
    double seconds = std::chrono::duration<double>(Clock::now()-start).count();
    auto s = e.stats();
    require(s.cache<=c.cache && s.peakCache<=c.cache && s.peakFootprint<c.budget,"budget failed");
    require(s.requests==126*8 && s.rows==120*16,"incorrect request count");
    // Cycle all three packed sizes under a budget of one worst-case route.
    // A larger replacement can require more than one small eviction.
    {
        Config limited=c;
        limited.compact=true;
        limited.splitReads=true;
        limited.cache=8*((layers.back().bytes()+16383)&~size_t(16383));
        limited.predict=0;
        Engine mixed(limited,layers,table,16);
        for (int t=0;t<12;++t) {
            const auto & route=t%2?a:b;
            mixed.moe(t%3,route,w,x,y);
            ref.moe(t%3,route,w,x,expected);
            require(relative(y,expected,2048)<0.0005,"compact cache changed output");
            auto usage=mixed.stats();
            require(usage.cache<=usage.capacity && usage.peakCache<=limited.cache,"compact cache overflow");
            if (t==0) require(usage.cache<limited.cache,"unused pages charged to compact cache");
        }
    }
    auto broken = table;
    broken.offset = 1ull<<40;
    Config brokenCfg = c;
    brokenCfg.gpu = false;
    mustThrow([&]{ Engine truncated(brokenCfg,layers,broken,16); });
    broken=table;
    broken.type=static_cast<ggml_type>(4); // obsolete Q4_2 has a zero block size
    mustThrow([&]{ Engine retiredType(brokenCfg,layers,broken,16); });
    broken.type=GGML_TYPE_COUNT;
    mustThrow([&]{ Engine unknownType(brokenCfg,layers,broken,16); });
    mustThrow([&]{ auto bad=brokenCfg; bad.threads=17; Engine readers(bad,layers,table,16); });
    auto badLayer=layers.front();
    badLayer.up.offset=1ull<<40;
    brokenCfg.splitReads=true;
    mustThrow([&]{ Engine missingUp(brokenCfg,{badLayer},table,16); });
    std::cout << "{\"kind\":\"synthetic_operators\",\"backend\":\"" << (gpu?"metal":"cpu")
              << "\",\"moe_max_relative_l2\":" << maxError
              << ",\"delta_max_abs\":" << (gpu?std::to_string(1e9*delta)+"e-9":"null")
              << ",\"cpu_cold_layer_ms\":" << cpuSeconds*1000
              << ",\"stress_120_layers_s\":" << seconds << ",\"stats\":" << s.json() << "}\n";
    return 0;
} catch(const std::exception & e) {
    std::cerr << e.what() << "\n";
    return 1;
}
