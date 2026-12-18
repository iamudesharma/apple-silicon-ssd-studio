// Exercise the exact GPU all-eight test and both indirect MoE kernels
// independently of host pressure, router probabilities and GGUF files.
#import <Metal/Metal.h>
#include "engine.hpp"
#include "profile.h"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unistd.h>

void checkContinuations(const std::vector<q4::Layer> & layers) {
    using namespace q4;
    @autoreleasepool {
        setenv("Q4_PAIR","1",1);
        auto gpu=metal();
        auto device=MTLCreateSystemDefaultDevice();
        auto queue=[device newCommandQueue];
        auto x=[device newBufferWithLength:8192 options:MTLResourceStorageModeShared];
        auto ids=[device newBufferWithLength:32 options:MTLResourceStorageModeShared];
        auto scores=[device newBufferWithLength:32 options:MTLResourceStorageModeShared];
        auto y=[device newBufferWithLength:8192 options:MTLResourceStorageModeShared];
        auto z=[device newBufferWithLength:8192 options:MTLResourceStorageModeShared];
        if (!x || !ids || !scores || !y || !z || !queue) throw std::bad_alloc();
        void * buffers[]={(__bridge void *)x,(__bridge void *)ids,(__bridge void *)scores,(__bridge void *)y};
        void * following[]={(__bridge void *)y,(__bridge void *)ids,(__bridge void *)scores,(__bridge void *)z};
        size_t offsets[4]={};
        Route r{255,24,92,3,74,0,252,128};
        Scores w{.31f,.22f,.13f,.10f,.09f,.08f,.05f,.02f};
        auto * input=static_cast<float *>(x.contents);
        for (unsigned i=0;i<2048;++i) input[i]=std::sin(.15f*i);
        std::memcpy(ids.contents,r.data(),sizeof(r));
        std::memcpy(scores.contents,w.data(),sizeof(w));
        for (const auto & layer:layers) {
            gpu->prepare(layer);
            q4_chain invalid{};
            invalid.second=2;
            try {
                gpu->continuation(invalid,layer,{});
                throw std::runtime_error("invalid continuation stage accepted");
            } catch (const std::out_of_range &) {}
            std::unique_ptr<Memory> allocation[K];
            Group slots;
            for (unsigned i=0;i<K;++i) {
                allocation[i]=gpu->allocate(layer.bytes());
                slots[i]=allocation[i].get();
                auto * p=slots[i]->data;
                for (auto t:{layer.gate,layer.up,layer.down}) {
                    if (pread(t.fd,p,t.bytes(),t.offset+i*t.bytes())!=ssize_t(t.bytes()))
                        throw std::runtime_error("read fixture");
                    p+=t.bytes();
                }
            }
            float expected[2048],expectedNext[2048];
            gpu->run(layer,slots,input,w,expected);
            Group rotated;
            for (unsigned i=0;i<K;++i) rotated[i]=slots[(i+1)%K];
            gpu->run(layer,rotated,expected,w,expectedNext);
            // Alternate two hits, each possible missing ID in each table,
            // then two hits again. A cancelled stage must not write z.
            for (int missing=-1;missing<=2*int(K);++missing) {
                std::array<Memory *,256> table{},next{};
                for (int i=0;i<int(K);++i) {
                    if (i!=missing) table[r[i]]=slots[i];
                    if (i+int(K)!=missing) next[r[i]]=rotated[i];
                }
                q4_chain c{},d{};
                d.second=1;
                if (!gpu->continuation(c,layer,table)) throw std::runtime_error("indirect Metal unavailable");
                if (!gpu->continuation(d,layer,next)) throw std::runtime_error("second snapshot unavailable");
                std::memset(y.contents,0x5a,8192);
                std::memset(z.contents,0x5a,8192);
                auto cmd=[queue commandBuffer];
                auto enc=[cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                c.encode(&c,(__bridge void *)enc,buffers,offsets);
                [enc endEncoding];
                enc=[cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                d.encode(&d,(__bridge void *)enc,following,offsets);
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                bool hit=missing<0 || missing>=int(K);
                bool nextHit=missing<0 || missing==2*int(K);
                if (cmd.status!=MTLCommandBufferStatusCompleted || *c.decision!=unsigned(hit) ||
                    *d.decision!=unsigned(nextHit) || std::memcmp(c.decision+1,r.data(),sizeof(r)) ||
                    (hit && std::memcmp(d.decision+1,r.data(),sizeof(r))))
                    throw std::runtime_error("invalid residency decision");
                auto verify=[](const void * result,const float * reference,bool active) {
                    if (active && std::memcmp(result,reference,8192))
                        throw std::runtime_error("indirect result changed");
                    auto * bytes=static_cast<const uint8_t *>(result);
                    for (int i=0;!active && i<8192;++i) if (bytes[i]!=0x5a)
                        throw std::runtime_error("miss changed destination");
                };
                verify(y.contents,expected,hit);
                verify(z.contents,expectedNext,nextHit);
            }
        }
    }
}
