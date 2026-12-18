// Tile independent output rows in the actual upstream Metal graph. Compare
// every output bit, not just language-model top-1. Hold one matrix at a time.
#include "profile.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>
#include "../src/dense.inc"

void upload(ggml_tensor * weight,gguf_context * meta,int fd,const char * name) {
    const size_t size=ggml_nbytes(weight);
    size_t offset=gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,gguf_find_tensor(meta,name));
    std::vector<char> page(4*1024*1024);
    for (size_t j=0;j<size;) {
        ssize_t r=pread(fd,page.data(),std::min(size-j,page.size()),offset+j);
        if (r<=0) throw std::runtime_error("failed matrix read");
        ggml_backend_tensor_set(weight,page.data(),j,r);
        j+=r;
    }
}

void sharedProjection(ggml_backend_t gpu,gguf_context * meta,ggml_context * desc,int fd,bool finish) {
    auto * ctx=ggml_init({4*1024*1024,nullptr,true});
    const char * gateName="blk.0.ffn_gate_shexp.weight";
    const char * upName="blk.0.ffn_up_shexp.weight";
    auto * gate=ggml_dup_tensor(ctx,ggml_get_tensor(desc,gateName));
    auto * up=ggml_dup_tensor(ctx,ggml_get_tensor(desc,upName));
    for (auto * w:{gate,up}) if (w->type!=GGML_TYPE_Q8_0 || w->ne[0]!=2048 || w->ne[1]!=512)
        throw std::runtime_error("unexpected shared FFN layout");
    auto * input=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,2048);
    auto * hidden=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,512);
    auto * factor=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,1);
    auto * inject=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,4);
    auto * residual=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,2048,4);
    const char * downName="blk.0.ffn_down_shexp.weight";
    auto * down=ggml_dup_tensor(ctx,ggml_get_tensor(desc,downName));
    ggml_tensor * src[]={gate,up,input};
    ggml_cgraph * graphs[]={ggml_new_graph(ctx),ggml_new_graph(ctx)};
    ggml_tensor * ys[2];
    constexpr int count=12;
    for (int j=0;j<count;++j) {
        if (finish) {
            auto * shared=q4_fuse(ctx,"q4d_shared",2048,1,{ggml_mul_mat(ctx,down,hidden),factor});
            ys[0]=q4_finish(ctx,input,shared,residual,inject);
            shared->op_params[GGML_INTERNAL_OP_PARAMS]=q4_shared_tag;
            ys[1]=q4_finish(ctx,input,shared,residual,inject);
        } else {
            ys[0]=ggml_swiglu_split(ctx,ggml_mul_mat(ctx,gate,input),ggml_mul_mat(ctx,up,input));
            ys[1]=ggml_custom_4d(ctx,GGML_TYPE_F32,512,1,1,1,src,3,nullptr,1,const_cast<char *>("q4d_swiglu"));
        }
        for (int k=0;k<2;++k) ggml_build_forward_expand(graphs[k],ys[k]);
    }
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,gpu);
    if (!buf) throw std::bad_alloc();
    if (finish) {
        setenv("Q4_TILE","8",1);
        upload(down,meta,fd,downName);
    } else {
        upload(gate,meta,fd,gateName);
        upload(up,meta,fd,upName);
    }
    float x[8192],output[2][8192];
    size_t size=ggml_nbytes(ys[0]);
    if (size!=ggml_nbytes(ys[1]) || size>sizeof(output[0])) throw std::runtime_error("shared output shape");
    std::vector<double> ms[2];
    std::mt19937 rng(85);
    for (int r=0;r<68;++r) {
        for (auto * t:{input,hidden,factor,inject,residual}) {
            float range=t==factor || t==inject ? 8.f : .25f;
            for (int i=0;i<ggml_nelements(t);++i)
                x[i]=std::uniform_real_distribution<float>(-range,range)(rng);
            ggml_backend_tensor_set(t,x,0,ggml_nbytes(t));
            if (!finish) break;
        }
        for (int j=0;j<2;++j) {
            int k=(j+r)%2;
            auto * p=q4_prof();
            *p={};
            if (ggml_backend_graph_compute(gpu,graphs[k])!=GGML_STATUS_SUCCESS ||
                !(p->graph_gpu>0) || p->dispatches!=(k ? count : count*3))
                throw std::runtime_error("invalid shared graph");
            if (r>=4) ms[k].push_back(p->graph_gpu/count);
            ggml_backend_tensor_get(ys[k],output[k],0,size);
        }
        if (memcmp(output[0],output[1],size))
            throw std::runtime_error("shared projection changed output");
    }
    for (auto & v:ms) std::sort(v.begin(),v.end());
    std::printf("{\"matrix\":\"%s\",\"samples_each\":64,\"old_gpu_ms\":%.7f,\"new_gpu_ms\":%.7f,\"bitwise_equal\":true}\n",
                finish?"shared_down":"shared_swiglu",(ms[0][31]+ms[0][32])*.5,(ms[1][31]+ms[1][32])*.5);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

void test(ggml_backend_t gpu, gguf_context * meta, ggml_context * desc, int fd, const char * name, bool rows) {
    auto * t=ggml_get_tensor(desc,name);
    if (!t || t->ne[2]!=1 || t->ne[3]!=1) throw std::runtime_error(name);
    const size_t size=ggml_nbytes(t);
    const int copies=size>50000000 ? 1 : 12;
    auto * ctx=ggml_init({2*1024*1024,nullptr,true});
    auto * weight=ggml_dup_tensor(ctx,t);
    auto * x=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,t->ne[0]);
    auto * g=ggml_new_graph(ctx);
    ggml_tensor * y=nullptr;
    for (int i=0;i<copies;++i) {
        y=ggml_mul_mat(ctx,weight,x);
        ggml_build_forward_expand(g,y);
    }
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,gpu);
    if (!buf) throw std::bad_alloc();
    upload(weight,meta,fd,name);
    std::vector<float> input(t->ne[0]),output(t->ne[1]),reference;
    std::mt19937 rng(85);
    for (float & v : input) v=std::uniform_real_distribution<float>(-0.25f,0.25f)(rng);
    ggml_backend_tensor_set(x,input.data(),0,ggml_nbytes(x));
    std::vector<double> elapsed[6];
    const char * groups[]={"2","1","4","8","16","quad"};
    const char * widths[]={"prior","1","2","4"};
    const char ** tiles=rows?widths:groups;
    const int variants=rows ? 4 : t->ne[0]==256 ? 6 : 5;
    for (int i=0;i<14;++i) {
        for (int j=0;j<variants;++j) {
            int k=i%2 ? variants-1-j : j;
            if (rows) {
                if (k) setenv("Q4_TILE",tiles[k],1);
                else unsetenv("Q4_TILE");
            } else setenv("Q4_DENSE_TEST",k==5?"4":tiles[k],1);
            if (k==5) setenv("Q4_QUADS","1",1); else unsetenv("Q4_QUADS");
            auto * p=q4_prof();
            *p={};
            if (ggml_backend_graph_compute(gpu,g)!=GGML_STATUS_SUCCESS || !(p->graph_gpu>0))
                throw std::runtime_error("Metal profiling failed");
            if (i>=2) elapsed[k].push_back(p->graph_gpu/copies);
            ggml_backend_tensor_get(y,output.data(),0,ggml_nbytes(y));
            if (!i && !j) reference=output;
            if (std::memcmp(output.data(),reference.data(),ggml_nbytes(y))!=0)
                throw std::runtime_error(std::string(name)+" tile changed output "+tiles[k]);
        }
    }
    std::printf("{\"matrix\":\"%s\",\"rows\":%lld,\"cols\":%lld,\"samples\":12,\"median_gpu_ms\":{",
                name,(long long)t->ne[1],(long long)t->ne[0]);
    for (int k=0;k<variants;++k) {
        auto & v=elapsed[k];
        std::sort(v.begin(),v.end());
        std::printf("%s\"%s\":%.7f",k?",":"",tiles[k],(v[5]+v[6])*.5);
    }
    std::puts("},\"bitwise_equal\":true}");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

#include "verify_pairs.inc"

int main(int argc,char **argv) try {
    bool rows=argc==3 && !std::strcmp(argv[2],"--rows");
    bool shared=argc==3 && !std::strcmp(argv[2],"--shared");
    bool finish=argc==3 && !std::strcmp(argv[2],"--finish");
    bool pairs=argc==3 && !std::strcmp(argv[2],"--verify-pairs");
    if (argc!=2 && !rows && !shared && !finish && !pairs)
        throw std::runtime_error("usage: q4-dense first-shard.gguf [--rows|--shared|--finish|--verify-pairs]");
    setenv("Q4_PROFILE","1",1);
    ggml_context * desc=nullptr;
    auto meta=gguf_init_from_file(argv[1],{true,&desc});
    int fd=open(argv[1],O_RDONLY);
    auto gpu=ggml_backend_metal_init();
    if (!meta || !desc || !gpu || fd<0 || fcntl(fd,F_NOCACHE,1))
        throw std::runtime_error("failed to open checkpoint or GPU");
    if (pairs) verifyPairs(gpu,meta,desc,fd);
    else if (shared || finish) sharedProjection(gpu,meta,desc,fd,finish);
    else if (rows) {
        for (auto name:{"blk.0.hc_attn_down_inject.weight","blk.0.ffn_gate_shexp.weight",
                        "blk.0.ffn_down_shexp.weight","blk.0.ssm_beta_alpha.weight",
                        "blk.0.attn_qkv_gate.weight","blk.0.ssm_out.weight",
                        "blk.3.attn_q.weight","blk.3.attn_k.weight","output.weight"})
            test(gpu,meta,desc,fd,name,true);
    } else for (auto name:{"blk.0.attn_qkv_gate.weight","blk.0.ssm_out.weight",
                    "blk.0.hc_attn_up.weight","output.weight"}) test(gpu,meta,desc,fd,name,false);
    ggml_backend_free(gpu);
    close(fd);
    gguf_free(meta); ggml_free(desc);
    return 0;
} catch(const std::exception & e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
