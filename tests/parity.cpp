// Compare identical teacher-forced token positions. Release each decoder
// before loading the next. Keep only the sampled FP32 distributions.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

using Dist = std::vector<float>;
using Trace = std::vector<Dist>;

Trace trace(const char * path,bool gpu,bool optimized=false) {
    for (auto key : {"Q4_HANDOFF","Q4_SPLIT_READS","Q4_PIPELINE"}) {
        if (gpu) setenv(key,"1",1); else unsetenv(key);
    }
    for (auto key : {"Q4_DENSE","Q4_PAIR","Q4_COMPACT","Q4_PROJECT","Q4_TILE","Q4_QUADS","Q4_TRIPLE","Q4_OVERLAP"})
        unsetenv(key);
    if (gpu) {
        setenv("Q4_DENSE","63",1);
        setenv("Q4_PAIR","1",1);
        setenv("Q4_COMPACT","1",1);
    }
    if (optimized) {
        setenv("Q4_DENSE",getenv("Q4_TEST_DENSE")?getenv("Q4_TEST_DENSE"):"511",1);
        if (getenv("Q4_TEST_OVERLAP")) setenv("Q4_OVERLAP","1",1);
        setenv("Q4_PROJECT","1",1);
        setenv("Q4_TILE","8",1);
        setenv("Q4_QUADS","1",1);
        if (getenv("Q4_TEST_TRIPLE")) setenv("Q4_TRIPLE","1",1);
    }
    setenv("Q4_METAL",gpu?"1":"0",1);
    setenv("Q4_PREFETCH",gpu?"8":"0",1);
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99; // keep the dense trunk on Metal in all three runs
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mp.use_extra_bufts = false;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
        llama_model_load_from_file(path,mp),llama_model_free);
    if (!model) throw std::runtime_error("model load failed");
    auto vocab = llama_model_get_vocab(model.get());
    auto cp = llama_context_default_params();
    cp.n_ctx=512; cp.n_batch=32; cp.n_ubatch=32; cp.n_seq_max=1;
    cp.n_threads=6; cp.n_threads_batch=6;
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(),cp),llama_free);
    if (!ctx) throw std::runtime_error("context failed");
    std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()),llama_batch_ext_free);
    Trace results;
    std::vector<const char *> prompts;
    for (const char * text : {"The capital of France is Paris.",
                             "def square(x):\n    return x * x\n",
                             "The sum of 27 and 15 is 42."}) {
        prompts.push_back(text);
        // Reset recurrent/KV state between requests but retain the expert
        // cache. This exercises a sequence of consecutive GPU hits.
        if (getenv("Q4_TEST_WARM")) prompts.push_back(text);
    }
    for (const char * text:prompts) {
        llama_memory_clear(llama_get_memory(ctx.get()),true);
        llama_token tokens[64];
        int count = llama_tokenize(vocab,text,int(std::strlen(text)),tokens,64,true,true);
        if (count<4 || count>32) throw std::runtime_error("bad token count");
        for (int start=0;start<count;) {
            int end = start==0 ? count-3 : start+1;
            llama_batch_ext_clear(batch.get());
            for (llama_pos pos=start; pos<end; ++pos) {
                auto i = llama_batch_ext_add_token(batch.get(),0,tokens[pos]);
                if (i<0 || !llama_batch_ext_set_pos(batch.get(),i,&pos) ||
                    !llama_batch_ext_set_output_logits(batch.get(),i,pos+1==end))
                    throw std::runtime_error("batch setup failed");
            }
            if (llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get()))
                throw std::runtime_error("decode failed");
            const float * logits = llama_get_logits_ith(ctx.get(),-1);
            if (!logits) throw std::runtime_error("no logits");
            results.emplace_back(logits,logits+llama_vocab_n_tokens(vocab));
            start = end;
        }
    }
    return results;
}

int main(int argc,char ** argv) try {
    if (argc!=2) throw std::runtime_error("usage: q4-parity first-shard.gguf");
    setenv("Q4_STREAM","1",1);
    setenv("Q4_CONTEXT","512",1);
    setenv("Q4_CACHE_MIB",getenv("Q4_TEST_CACHE")?getenv("Q4_TEST_CACHE"):"256",1);
    setenv("Q4_STATS","1",1);
    ggml_backend_load_all();
    llama_backend_init();
    auto reference = trace(argv[1],false);
    auto oldMetal = trace(argv[1],true);
    auto accelerated = trace(argv[1],true,true);
    size_t expected=getenv("Q4_TEST_WARM") ? 24 : 12;
    if (reference.size()!=expected || oldMetal.size()!=expected || accelerated.size()!=expected)
        throw std::runtime_error("incomplete logit traces");
    size_t changed=0;
    double maxChange=0;
    unsigned top=0;
    double totalKL=0,maxKL=0,maxRms=0;
    for (size_t i=0;i<reference.size();++i) {
        auto & a=reference[i];
        auto & b=accelerated.at(i);
        auto & prior=oldMetal.at(i);
        auto ma=std::max_element(a.begin(),a.end()), mb=std::max_element(b.begin(),b.end());
        top += (ma-a.begin()==mb-b.begin());
        double sa=0,sb=0,delta=0,sq=0;
        for (size_t j=0;j<a.size();++j) {
            changed+=std::memcmp(&prior.at(j),&b.at(j),sizeof(float))!=0;
            maxChange=std::max(maxChange,std::abs(double(prior[j])-b[j]));
            double av=a[j]-double(*ma),bv=b.at(j)-double(*mb);
            if (!std::isfinite(av) || !std::isfinite(bv)) throw std::runtime_error("nonfinite logits");
            sa+=std::exp(av); sb+=std::exp(bv); delta+=std::exp(av)*(av-bv);
            sq+=std::pow(double(a[j])-b[j],2);
        }
        double kl=delta/sa+std::log(sb/sa);
        totalKL+=kl; maxKL=std::max(maxKL,kl);
        maxRms=std::max(maxRms,std::sqrt(sq/a.size()));
    }
    std::printf("{\"positions\":%zu,\"vocab\":%zu,\"top1_matches\":%u,\"mean_kl\":%.9g,"
                "\"max_kl\":%.9g,\"max_logit_rmse\":%.9g,\"metal_changed_logits\":%zu,\"metal_max_abs\":%.9g}\n",
                reference.size(),reference.front().size(),top,totalKL/reference.size(),maxKL,maxRms,changed,maxChange);
    llama_backend_free();
    return top==reference.size() && maxKL<1e-3 && !changed ? 0 : 2;
} catch (const std::exception & e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
