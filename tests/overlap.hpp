// A shared FFN and routed FFN accept the same input and can run independently.
// Test their actual host schedule, excluding SSD waits and the residual merge.
#include "engine.hpp"
#include "ggml-cpu.h"
#include "gguf.h"

struct RoutedProbe {
    std::unique_ptr<q4::Compute> gpu=q4::metal();
    std::unique_ptr<q4::Memory> buffers[q4::K];
    q4::Group slots{};
    q4::Layer layer;
    q4::Scores weights{.25f,.22f,.13f,.11f,.1f,.09f,.06f,.04f};

    explicit RoutedProbe(const char * path) {
        ggml_cpu_init();
        ggml_context * desc=nullptr;
        auto meta=gguf_init_from_file(path,{true,&desc});
        std::unique_ptr<ggml_context,decltype(&ggml_free)> context(desc,ggml_free);
        std::unique_ptr<gguf_context,decltype(&gguf_free)> header(meta,gguf_free);
        std::unique_ptr<FILE,decltype(&fclose)> file(fopen(path,"rb"),fclose);
        if (!meta || !desc || !file) throw std::runtime_error("bad GGUF");
        auto tensor=[&](const char * name,int cols,int rows) {
            auto index=gguf_find_tensor(meta,name);
            auto * t=ggml_get_tensor(desc,name);
            if (index<0 || !t || t->ne[0]!=cols || t->ne[1]!=rows || t->ne[2]!=256 || t->ne[3]!=1)
                throw std::runtime_error(name);
            return q4::Tensor{-1,gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,index),
                              t->type,unsigned(cols),unsigned(rows)};
        };
        layer={tensor("blk.0.ffn_gate_exps.weight",2048,512),
               tensor("blk.0.ffn_up_exps.weight",2048,512),
               tensor("blk.0.ffn_down_exps.weight",512,2048)};
        gpu->prepare(layer);
        for (unsigned i=0;i<q4::K;++i) {
            buffers[i]=gpu->allocate(layer.bytes());
            slots[i]=buffers[i].get();
            auto dst=slots[i]->data;
            for (auto t:{layer.gate,layer.up,layer.down}) {
                if (fseeko(file.get(),t.offset+i*t.bytes(),SEEK_SET) ||
                    fread(dst,t.bytes(),1,file.get())!=1) throw std::runtime_error("short expert read");
                dst+=t.bytes();
            }
        }
    }

    NSDictionary * compare(MLModel * model,id<MLFeatureProvider> input,NSData * raw,int n) {
        std::vector<float> x(n*2048),y(n*2048),reference;
        auto data=static_cast<const float *>(raw.bytes);
        for (int t=0;t<n;++t) for (int c=0;c<2048;++c) x[t*2048+c]=data[c*n+t];
        std::vector<double> samples[3];
        // Reverse the order on alternate rounds. Use the same prompt queue
        // depth in all three conditions. No extra thread for the single row.
        for (int r=0;r<28;++r) for (int j=0;j<3;++j) @autoreleasepool {
            const int mode=r%2 ? (2-j) : j;
            NSError * error=nil;
            id<MLFeatureProvider> prediction=nil;
            double start=now();
            for (int t=0;t<n;) {
                int end=std::min(n,t+int(q4::PromptDepth));
                for (;t<end;++t)
                    gpu->enqueue(layer,slots,&x[t*2048],weights,&y[t*2048]);
                if (mode==2 && !prediction)
                    prediction=[model predictionFromFeatures:input error:&error];
                gpu->flush();
                if (mode==2) require(prediction!=nil,error,"overlapped prediction failed");
            }
            if (mode==1) prediction=[model predictionFromFeatures:input error:&error];
            double elapsed=now()-start;
            if (mode) require(prediction!=nil,error,"serial prediction failed");
            if (reference.empty()) reference=y;
            if (y!=reference) throw std::runtime_error("Metal result changed during overlap");
            if (r>=4) samples[mode].push_back(elapsed);
        }
        auto median=[](auto & v) {
            std::sort(v.begin(),v.end());
            return (v[11]+v[12])/2;
        };
        return @{@"samples_each":@24,@"routed_metal_ms":@(median(samples[0])),
                 @"serial_ms":@(median(samples[1])),@"overlap_ms":@(median(samples[2])),
                 @"routed_bitwise_equal":@YES};
    }
};
