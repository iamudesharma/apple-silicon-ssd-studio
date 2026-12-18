    // Each verification row has a separate hidden slice. No per-expert
    // partial matrices, extra weight copies or changes to the routed sum.
    static constexpr size_t batchRows=8;
    static_assert(PromptDepth<=batchRows && K==8 && sizeof(Scores)==K*sizeof(float));
    std::map<Types,Pair> batchPipelines;
    id<MTLBuffer> batchHidden;
    bool batchHandoff=false, verifyBatch=false, batchCollecting=false, loggedBatch=false;

    void prepareBatch(const Types & types, MTLFunctionConstantValues * values) {
        const char * mode=std::getenv("Q4_BATCH_PROJECT");
        if (!mode || !projection || parallel || device.argumentBuffersSupport!=MTLArgumentBuffersTier2)
            return;
        for (auto type:types)
            if (type!=16 && type!=17 && type!=18 && type!=22) return;
        verifyBatch=!std::strcmp(mode,"verify");
        batchHandoff=!std::strcmp(mode,"handoff");
        if (!verifyBatch && !batchHandoff && std::strcmp(mode,"1")) return;
        if (!batchHidden) {
            batchHidden=[device newBufferWithLength:batchRows*K*512*sizeof(float)
                    options:MTLResourceStorageModePrivate];
            if (!batchHidden) throw std::bad_alloc();
        }
        Pair pair{pipeline(@"q4_batch_gate",values),pipeline(@"q4_batch_down",values)};
        if (pair.down.maxTotalThreadsPerThreadgroup<downWidth()*32)
            throw std::runtime_error("insufficient SIMD groups for batched projection");
        batchPipelines.emplace(types,pair);
    }

    // Caller supplies contiguous FP32 input and destination rows and keeps
    // all indirect resources alive through completion of this command buffer.
    void encodeBatch(id<MTLComputeCommandEncoder> enc,id<MTLBuffer> dst,size_t offset,
                     const Layer & l,const Group * slots,const Scores * scores,unsigned count) {
        if (!enc || !count || count>batchRows || l.gate.cols!=2048 || l.gate.rows!=512 ||
                offset>dst.length || count*vectorBytes>dst.length-offset)
            throw std::runtime_error("invalid Metal projection batch");
        auto * trace=q4_prof();
        double start=trace ? q4_clock_ms() : 0;
        const Pair & pair=batchPipelines.at(key(l));
        Shape shape{2048,512,uint32_t(l.gate.rowBytes()),uint32_t(l.up.rowBytes()),
                    uint32_t(l.down.rowBytes())};
        uint64_t addresses[batchRows*K];
        __unsafe_unretained id<MTLResource> residents[batchRows*K];
        for (unsigned row=0;row<count;++row) {
            for (unsigned rank=0;rank<K;++rank) {
                const unsigned i=row*K+rank;
                auto buffer=static_cast<Shared *>(slots[row][rank])->buffer;
                addresses[i]=buffer.gpuAddress;
                if (!addresses[i]) throw std::runtime_error("missing batched expert address");
                residents[i]=buffer;
            }
        }
        [enc useResources:residents count:count*K usage:MTLResourceUsageRead];
        [enc setComputePipelineState:pair.gate];
        [enc setBytes:addresses length:count*K*sizeof(uint64_t) atIndex:0];
        [enc setBuffer:input offset:0 atIndex:1];
        [enc setBuffer:batchHidden offset:0 atIndex:2];
        [enc setBytes:&shape length:sizeof(shape) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(shape.ff/gateRows(),K,count)
            threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:pair.down];
        [enc setBuffer:batchHidden offset:0 atIndex:1];
        [enc setBuffer:dst offset:offset atIndex:2];
        [enc setBytes:scores length:count*sizeof(Scores) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(shape.dim/downRows(),count,1)
            threadsPerThreadgroup:MTLSizeMake(downWidth()*32,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (trace) {
            trace->moe_encode+=q4_clock_ms()-start;
            trace->tiled_experts+=count;
        }
    }

    void finishBatch() {
        const bool batched=queued>1 || verifyBatch;
        if (batched) {
            id<MTLCommandBuffer> cmd=[queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
            encodeBatch(enc,output,0,groupLayer,groupSlots,groupWeights,queued);
            [enc endEncoding];
            finish(cmd);
            for (unsigned t=0;t<queued;++t)
                std::memcpy(destinations[t],(char *)output.contents+t*vectorBytes,vectorBytes);
        }
        // The reference runs on exactly the same pinned bytes and input.
        if (!batched || verifyBatch) {
            id<MTLCommandBuffer> cmd=[queue commandBuffer];
            for (unsigned t=0;t<queued;++t) {
                size_t off=t*vectorBytes;
                encode(cmd,output,off,groupLayer,groupSlots[t],groupWeights[t],off);
            }
            finish(cmd);
            for (unsigned t=0;t<queued;++t) {
                const void * ref=(char *)output.contents+t*vectorBytes;
                if (!batched) std::memcpy(destinations[t],ref,vectorBytes);
                else if (std::memcmp(destinations[t],ref,vectorBytes))
                    throw std::runtime_error("batched Metal expert output differs from individual rows");
            }
        }
        if (batched && !loggedBatch) {
            std::fprintf(stderr,"q4_batch: %u independent routed rows%s\n",queued,
                         verifyBatch?", checking every batched output bitwise":"");
            loggedBatch=true;
        }
        queued=0;
        batchCollecting=false;
    }
