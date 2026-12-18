#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "engine.hpp"
#include "profile.h"
#include "q4_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <map>
#include <random>
#include <stdexcept>

namespace q4 {
namespace {
using Pipeline = id<MTLComputePipelineState>;
struct Shared final : Memory {
    id<MTLBuffer> buffer;
    Shared(id<MTLDevice> dev,size_t bytes) {
        buffer = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buffer) throw std::bad_alloc();
        data = static_cast<uint8_t *>([buffer contents]);
    }
};

void check(NSError * err) {
    if (err) throw std::runtime_error([[err localizedDescription] UTF8String]);
}
struct Shape { uint32_t dim, ff, gateRow, upRow, downRow; };
using Types = std::array<uint16_t,3>;
struct Pair { Pipeline gate, down; };

class M1 final : public Compute {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLBuffer> input, hidden, output;
    std::map<Types,Pair> pipelines;
    std::map<Types,Pair> indirect;
    Pipeline select;
    struct Snapshot {
        id<MTLBuffer> table, selection, sizes, grids;
        __unsafe_unretained id<MTLResource> residents[256];
        unsigned nResident=0;
        const Layer * candidate=nullptr;
    } snapshots[2];
    // The alternating A/B runs only improved consistently on IQ2_XXS gates.
    bool parallel = std::getenv("Q4_PARALLEL")!=nullptr;
    int mode = std::getenv("Q4_VECTOR_IQ") ? std::atoi(std::getenv("Q4_VECTOR_IQ")) : -1;
    bool projection = std::getenv("Q4_PROJECT") && std::atoi(std::getenv("Q4_PROJECT"))==1;
    unsigned downWidth() const { return projection ? 8 : 4; }
    unsigned gateRows() const { return projection ? 8 : 4; }
    unsigned downRows() const { return projection ? 16 : 4; }
    Pipeline pipeline(NSString * name, MTLFunctionConstantValues * values) {
        NSError * err = nil;
        id<MTLFunction> f = values ?
            [library newFunctionWithName:name constantValues:values error:&err] :
            [library newFunctionWithName:name];
        if (!f) { check(err); throw std::runtime_error("missing MSL function"); }
        Pipeline p = [device newComputePipelineStateWithFunction:f error:&err];
        if (!p) { check(err); throw std::runtime_error("failed to build compute pipeline"); }
        if (p.threadExecutionWidth!=32 || p.maxTotalThreadsPerThreadgroup<128)
            throw std::runtime_error("expected Apple 32-lane SIMD groups");
        return p;
    }
    static Types key(const Layer & l) {
        return {uint16_t(l.gate.type),uint16_t(l.up.type),uint16_t(l.down.type)};
    }
    static void finish(id<MTLCommandBuffer> cmd) {
        auto * trace=q4_prof();
        double a=trace ? q4_clock_ms() : 0;
        [cmd commit];
        double b=trace ? q4_clock_ms() : 0;
        [cmd waitUntilCompleted];
        if (trace) {
            trace->moe_commit+=b-a;
            trace->moe_wait+=q4_clock_ms()-b;
            trace->moe_gpu+=(cmd.GPUEndTime-cmd.GPUStartTime)*1000;
        }
        if (cmd.status!=MTLCommandBufferStatusCompleted) {
            check(cmd.error);
            throw std::runtime_error("Metal command failed");
        }
    }
public:
    M1() {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (!device || !device.hasUnifiedMemory || ![device supportsFamily:MTLGPUFamilyApple7])
                throw std::runtime_error("Apple7 or newer Metal unified memory device required");
            queue = [device newCommandQueue];
            NSError * err = nil;
            MTLCompileOptions * options = [MTLCompileOptions new];
            options.mathMode = MTLMathModeSafe;
            library = [device newLibraryWithSource:[NSString stringWithUTF8String:q4_source]
                                    options:options error:&err];
            if (!library) { check(err); throw std::runtime_error("MSL compiler unavailable"); }
            input = [device newBufferWithLength:batchRows*vectorBytes options:MTLResourceStorageModeShared];
            output = [device newBufferWithLength:PromptDepth*2048*sizeof(float) options:MTLResourceStorageModeShared];
            hidden = [device newBufferWithLength:512*K*sizeof(float) options:MTLResourceStorageModePrivate];
            if (!queue || !input || !hidden || !output) throw std::bad_alloc();
            std::fprintf(stderr,"q4: %s, shared Metal expert buffers\n",[device.name UTF8String]);
        }
    }
    std::unique_ptr<Memory> allocate(size_t bytes) override {
        return std::make_unique<Shared>(device,bytes);
    }
    void prepare(const Layer & l) override {
        @autoreleasepool {
            auto types = key(l);
            if (l.gate.cols%16 || l.gate.rows%16 || l.gate.cols>2048 || l.gate.rows>512)
                throw std::runtime_error("unsupported Metal dimensions");
            if (pipelines.count(types)) return;
            MTLFunctionConstantValues * values = [MTLFunctionConstantValues new];
            for (unsigned i=0; i<3; ++i) {
                auto t = types[i];
                if (!(t==2 || t==8 || (t>=10 && t<=14) || (t>=16 && t<=23) || t==29))
                    throw std::runtime_error("unsupported Metal quantization: "+std::to_string(t));
                [values setConstantValue:&t type:MTLDataTypeUShort atIndex:i];
            }
            bool vectorIQ = mode<0 ? l.gate.type==GGML_TYPE_IQ2_XXS : mode!=0;
            [values setConstantValue:&vectorIQ type:MTLDataTypeBool atIndex:3];
            [values setConstantValue:&projection type:MTLDataTypeBool atIndex:4];
            pipelines.emplace(types, Pair{pipeline(@"q4_gate_up",values),pipeline(parallel?@"q4_down_parallel":@"q4_down",values)});
            if (pipelines.at(types).down.maxTotalThreadsPerThreadgroup < (parallel ? 256 : downWidth()*32))
                throw std::runtime_error("insufficient SIMD groups for expert projection");
            prepareBatch(types,values);
            if (!batchPipelines.count(types)) prepareGroup(types,values);
            if (std::getenv("Q4_PAIR") && device.argumentBuffersSupport==MTLArgumentBuffersTier2) {
                indirect.emplace(types,Pair{pipeline(@"q4_cached_gate",values),pipeline(@"q4_cached_down",values)});
                if (indirect.at(types).down.maxTotalThreadsPerThreadgroup<downWidth()*32)
                    throw std::runtime_error("insufficient SIMD groups for cached projection");
                if (!select) {
                    select=pipeline(@"q4_select",nil);
                    for (auto & stage:snapshots) {
                        stage.table=[device newBufferWithLength:256*8 options:MTLResourceStorageModeShared];
                        stage.selection=[device newBufferWithLength:256 options:MTLResourceStorageModeShared];
                        stage.sizes=[device newBufferWithLength:128*12 options:MTLResourceStorageModeShared];
                        stage.grids=[device newBufferWithLength:128*12 options:MTLResourceStorageModePrivate];
                        if (!stage.table || !stage.selection || !stage.sizes || !stage.grids) throw std::bad_alloc();
                    }
                }
            }
        }
    }
private:
    Group pending{};
    Scores weights{};
    const Layer * layer = nullptr;
    id<MTLCommandBuffer> submitted;
    id<MTLCommandBuffer> commands[PromptDepth];
    float * destinations[PromptDepth];
    unsigned queued=0;
    static constexpr size_t vectorBytes=2048*sizeof(float);
#include "group.inc"
#include "batch_project.inc"
#include "batch_handoff.inc"
private:
    void encode(id<MTLCommandBuffer> cmd,id<MTLBuffer> dst,size_t offset,
                const Layer & l, const Group & slots,const Scores & scores,size_t inputOffset=0,
                id<MTLComputeCommandEncoder> existing=nil) {
        auto * trace=q4_prof();
        double begin=trace ? q4_clock_ms() : 0;
        const Pair & pair = pipelines.at(key(l));
        if (trace && projection) ++trace->tiled_experts;
        Shape shape{l.gate.cols,l.gate.rows,uint32_t(l.gate.rowBytes()),
                    uint32_t(l.up.rowBytes()),uint32_t(l.down.rowBytes())};
        id<MTLComputeCommandEncoder> enc = existing ?: [cmd computeCommandEncoder];
        if (!enc) throw std::bad_alloc();
        for (unsigned i=0; i<K; ++i)
            [enc setBuffer:static_cast<Shared *>(slots[i])->buffer offset:0 atIndex:i];
        [enc setBytes:&shape length:sizeof(shape) atIndex:10];
        [enc setComputePipelineState:pair.gate];
        [enc setBuffer:input offset:inputOffset atIndex:8];
        [enc setBuffer:hidden offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((shape.ff+gateRows()-1)/gateRows(),K,1)
             threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:pair.down];
        [enc setBuffer:hidden offset:0 atIndex:8];
        [enc setBuffer:dst offset:offset atIndex:9];
        [enc setBytes:scores.data() length:sizeof(scores) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(parallel?shape.dim:(shape.dim+downRows()-1)/downRows(),1,1)
             threadsPerThreadgroup:MTLSizeMake(parallel?256:downWidth()*32,1,1)];
        if (existing) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        else [enc endEncoding];
        if (trace) trace->moe_encode+=q4_clock_ms()-begin;
    }
    static void prepend(void * ctx,void * cb,void * enc,void * buffer,size_t offset) {
        M1 & self=*static_cast<M1 *>(ctx);
        self.submitted=(__bridge id<MTLCommandBuffer>)cb;
        self.encode(self.submitted,(__bridge id<MTLBuffer>)buffer,offset,
                    *self.layer,self.pending,self.weights,0,(__bridge id<MTLComputeCommandEncoder>)enc);
        if (auto * p=q4_prof()) ++p->combined;
    }
public:
    bool continuation(q4_chain & c,const Layer & l,const std::array<Memory *,256> & slots) override {
        if (!select || parallel) return false;
        if (c.second>=2) throw std::out_of_range("invalid continuation stage");
        auto & snapshot=snapshots[c.second];
        snapshot.candidate=&l;
        auto * addr=static_cast<uint64_t *>(snapshot.table.contents);
        snapshot.nResident=0;
        for (unsigned i=0;i<256;++i) {
            addr[i]=0;
            if (slots[i]) {
                auto buf=static_cast<Shared *>(slots[i])->buffer;
                addr[i]=buf.gpuAddress;
                snapshot.residents[snapshot.nResident++]=buf;
            }
        }
        c.decision=static_cast<uint32_t *>(snapshot.selection.contents);
        *c.decision=2;
        c.sizes=static_cast<uint32_t *>(snapshot.sizes.contents);
        c.grids=(__bridge void *)snapshot.grids;
        c.owner=this;
        c.encode=[](q4_chain * c,void * encoder,void ** buffers,size_t * off) {
            auto & self=*static_cast<M1 *>(c->owner);
            auto & stage=self.snapshots[c->second];
            auto & l=*stage.candidate;
            id<MTLComputeCommandEncoder> enc=(__bridge id<MTLComputeCommandEncoder>)encoder;
            auto bind=[&](int arg,int src) {
                [enc setBuffer:(__bridge id<MTLBuffer>)buffers[src] offset:off[src] atIndex:arg];
            };
            [enc useResources:stage.residents count:stage.nResident usage:MTLResourceUsageRead];
            [enc setComputePipelineState:self.select];
            bind(0,1);
            bind(1,2);
            [enc setBuffer:stage.table offset:0 atIndex:2];
            [enc setBuffer:stage.selection offset:0 atIndex:3];
            [enc setBuffer:stage.sizes offset:0 atIndex:4];
            [enc setBuffer:stage.grids offset:0 atIndex:5];
            if (c->second) {
                [enc setBuffer:self.snapshots[0].selection offset:0 atIndex:6];
            } else {
                const uint32_t enabled=1;
                [enc setBytes:&enabled length:sizeof(enabled) atIndex:6];
            }
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            const auto & p=self.indirect.at(key(l));
            c->tiled_experts=self.projection;
            Shape shape{l.gate.cols,l.gate.rows,uint32_t(l.gate.rowBytes()),uint32_t(l.up.rowBytes()),uint32_t(l.down.rowBytes())};
            uint32_t dims[]={shape.ff/self.gateRows(),K,1,shape.dim/self.downRows(),1,1};
            std::memcpy(c->sizes,dims,sizeof(dims));
            c->count=2;
            [enc setComputePipelineState:p.gate];
            [enc setBuffer:stage.selection offset:0 atIndex:0];
            bind(1,0);
            [enc setBuffer:self.hidden offset:0 atIndex:2];
            [enc setBytes:&shape length:sizeof(shape) atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:stage.grids indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:p.down];
            [enc setBuffer:self.hidden offset:0 atIndex:1];
            bind(2,3);
            [enc setBuffer:stage.selection offset:48 atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:stage.grids indirectBufferOffset:12 threadsPerThreadgroup:MTLSizeMake(self.downWidth()*32,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        return true;
    }
    void enqueue(const Layer & l,const Group & slots,const float * x,const Scores & scores,float * y) override {
        @autoreleasepool {
            if (queued>=PromptDepth || l.gate.cols!=2048) throw std::runtime_error("invalid prefill queue");
            bool batch=!batchPipelines.empty() && l.gate.rows==512 && batchPipelines.count(key(l));
            bool group=!batch && !grouped.empty() && l.gate.rows==512 && grouped.count(key(l));
            if (queued && (batch!=batchCollecting || group!=collecting ||
                           ((batch || group) && key(l)!=key(groupLayer)))) flush();
            size_t off=queued*vectorBytes;
            std::memcpy((char *)input.contents+off,x,vectorBytes);
            if (batch || group) {
                if (!queued) groupLayer=l;
                batchCollecting=batch;
                collecting=group;
                groupSlots[queued]=slots;
                groupWeights[queued]=scores;
                destinations[queued++]=y;
                return;
            }
            id<MTLCommandBuffer> cmd=[queue commandBuffer];
            encode(cmd,output,off,l,slots,scores,off);
            destinations[queued]=y;
            commands[queued++]=cmd;
            // All commands use the same queue and hazard-tracked hidden buffer.
            auto * trace=q4_prof();
            double t0=trace?q4_clock_ms():0;
            [cmd commit];
            if (trace) trace->moe_commit+=q4_clock_ms()-t0;
        }
    }
    void flush() override {
        if (!queued) return;
        if (batchCollecting) {
            @autoreleasepool { finishBatch(); }
            return;
        }
        if (collecting) {
            @autoreleasepool { finishGroup(); }
            return;
        }
        auto * trace=q4_prof();
        double t0=trace?q4_clock_ms():0;
        [commands[queued-1] waitUntilCompleted];
        if (trace) trace->moe_wait+=q4_clock_ms()-t0;
        for (unsigned j=0;j<queued;++j) {
            id<MTLCommandBuffer> cmd=commands[j];
            if (cmd.status!=MTLCommandBufferStatusCompleted) throw std::runtime_error("prompt command failed");
            if (trace) trace->moe_gpu+=(cmd.GPUEndTime-cmd.GPUStartTime)*1000;
        }
        for (unsigned j=0;j<queued;++j) {
            std::memcpy(destinations[j],(char *)output.contents+j*vectorBytes,vectorBytes);
            commands[j]=nil;
        }
        queued=0;
    }
    uint64_t metalBytes() const override { return device.currentAllocatedSize; }
    void cancelPending() noexcept override {
        // Never call flush() during unwinding. Destinations belong to the
        // abandoned graph. Only committed commands may still read the slots.
        @autoreleasepool {
            auto fence=[](id<MTLCommandBuffer> cmd) {
                const auto status=cmd.status;
                if (status==MTLCommandBufferStatusCommitted || status==MTLCommandBufferStatusScheduled)
                    [cmd waitUntilCompleted];
            };
            fence(submitted);
            submitted=nil;
            for (unsigned j=0;j<queued;++j) {
                fence(commands[j]);
                commands[j]=nil;
                destinations[j]=nullptr;
            }
            queued=handoffRows=0;
            collecting=batchCollecting=false;
            layer=nullptr;
            if (q4_next()->owner==this) *q4_next()={};
            if (q4_extension()->owner==this) *q4_extension()={};
            if (q4_continuation()->owner==this) *q4_continuation()={};
        }
    }
    void retire() override {
        // The graph must finish before demand can reuse any expert storage.
        if (submitted) {
            const auto status=submitted.status;
            if (status==MTLCommandBufferStatusCommitted || status==MTLCommandBufferStatusScheduled)
                [submitted waitUntilCompleted];
            if (submitted.status!=MTLCommandBufferStatusCompleted)
                throw std::runtime_error("combined routed Metal dispatch failed");
            submitted=nil;
        }
    }
    void run(const Layer & l, const Group & slots, const float * x,
             const Scores & scores, float * out) override {
        @autoreleasepool {
            if (queued || handoffRows || submitted) throw std::runtime_error("overlapping Metal routes");
            std::memcpy(input.contents,x,l.gate.cols*sizeof(float));
            auto * hand=q4_next();
            if (hand->source && hand->source->data==out && ggml_nelements(hand->source)==l.gate.cols) {
                layer=&l;
                pending=slots;
                weights=scores;
                hand->owner=this;
                hand->encode=&prepend;
                return;
            }
            id<MTLCommandBuffer> cmd=[queue commandBuffer];
            encode(cmd,output,0,l,slots,scores);
            finish(cmd);
            std::memcpy(out,output.contents,l.gate.cols*sizeof(float));
        }
    }
    double testDelta() {
        @autoreleasepool {
            auto p = pipeline(@"q4_delta_check",nil);
            Shared a(device,128*128*4), b(device,16*388*4), c(device,16*128*4);
            auto s = reinterpret_cast<float *>(a.data);
            auto x = reinterpret_cast<float *>(b.data);
            auto y = reinterpret_cast<float *>(c.data);
            std::mt19937 rng(233);
            std::uniform_real_distribution<float> dist(-0.15f,0.15f);
            std::generate_n(x,16*388,[&]{return dist(rng);});
            std::generate_n(s,128*128,[&]{return dist(rng);});
            std::vector<float> state(s,s+128*128);
            for (int t=0;t<16;++t) {
                x[t*388+384] = -0.02f*(t+1);
                x[t*388+385] = 0.1f+0.05f*t;
            }
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) throw std::bad_alloc();
            [enc setComputePipelineState:p];
            [enc setBuffer:a.buffer offset:0 atIndex:0];
            [enc setBuffer:b.buffer offset:0 atIndex:1];
            [enc setBuffer:c.buffer offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(128,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding];
            finish(cmd);
            double err = 0;
            auto compare = [&](float got,float ref) {
                if (!std::isfinite(got)) throw std::runtime_error("non-finite GDN");
                err = std::max(err,std::abs(double(got)-ref));
            };
            for (int t=0;t<16;++t) {
                float * z = x+388*t;
                for (int r=0;r<128;++r) {
                    float * row = state.data()+128*r;
                    float projection = 0, result = 0;
                    for (int j=0;j<128;++j) {
                        row[j] *= std::exp(z[384]);
                        projection += row[j]*z[128+j];
                    }
                    float d = (z[256+r]-projection)*z[385];
                    for (int j=0;j<128;++j) {
                        row[j] += d*z[128+j];
                        result += row[j]*z[j];
                    }
                    compare(y[128*t+r],result/std::sqrt(128.f));
                }
            }
            for (int i=0;i<128*128;++i) compare(s[i],state[i]);
            return err;
        }
    }
};
} // namespace
std::unique_ptr<Compute> metal() { return std::make_unique<M1>(); }
int thermalState() { return int([NSProcessInfo processInfo].thermalState); }
double checkDelta() { return M1().testDelta(); }
} // namespace q4
