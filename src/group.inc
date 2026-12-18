    // The engine keeps these Memory objects pinned until flush() returns.
    // Only activation scratch is additional. We never retain a weight copy.
    struct GroupJob { uint64_t address; uint32_t first, second; };
    static_assert(sizeof(GroupJob)==16 && K==8);
    std::map<Types,Pair> grouped;
    Pipeline reduceGroup;
    id<MTLBuffer> groupHidden, groupPartial;
    Group groupSlots[PromptDepth];
    Scores groupWeights[PromptDepth];
    Layer groupLayer{};
    bool collecting=false, verifyGroups=false, loggedGroup=false;

    void prepareGroup(const Types & types, MTLFunctionConstantValues * values) {
        const char * option=std::getenv("Q4_GROUP_EXPERTS");
        if (!option || !projection || parallel || device.argumentBuffersSupport!=MTLArgumentBuffersTier2)
            return;
        verifyGroups=!std::strcmp(option,"verify");
        if (!verifyGroups && std::strcmp(option,"1")) return;
        for (auto type:types)
            if (type!=16 && type!=17 && type!=18 && type!=22) return;
        if (!reduceGroup) {
            reduceGroup=pipeline(@"q4_group_reduce",nil);
            groupHidden=[device newBufferWithLength:PromptDepth*K*512*sizeof(float)
                    options:MTLResourceStorageModePrivate];
            groupPartial=[device newBufferWithLength:PromptDepth*K*vectorBytes
                    options:MTLResourceStorageModePrivate];
            if (!groupHidden || !groupPartial) throw std::bad_alloc();
        }
        grouped.emplace(types,Pair{pipeline(@"q4_group_gate",values),pipeline(@"q4_group_down",values)});
    }

    void finishGroup() {
        auto * trace=q4_prof();
        const auto & l=groupLayer;
        double start=trace ? q4_clock_ms() : 0;
        GroupJob jobs[PromptDepth*K];
        __unsafe_unretained id<MTLResource> residents[PromptDepth*K];
        unsigned n=0;
        for (unsigned i=0;i<queued*K;++i) {
            auto * slot=static_cast<Shared *>(groupSlots[i/K][i%K]);
            const uint64_t address=slot->buffer.gpuAddress;
            if (!address) throw std::runtime_error("missing grouped expert address");
            unsigned j=0;
            while (j<n && (jobs[j].address!=address || jobs[j].first!=jobs[j].second)) ++j;
            if (j==n) {
                residents[n]=slot->buffer;
                jobs[n++]={address,i,i};
            } else {
                jobs[j].second=i;
            }
        }
        const unsigned pairs=queued*K-n;
        if (pairs) {
            const auto & pair=grouped.at(key(l));
            Shape shape{2048,512,uint32_t(l.gate.rowBytes()),uint32_t(l.up.rowBytes()),
                        uint32_t(l.down.rowBytes())};
            id<MTLCommandBuffer> cmd=[queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
            if (!enc) throw std::bad_alloc();
            [enc useResources:residents count:n usage:MTLResourceUsageRead];
            [enc setComputePipelineState:pair.gate];
            [enc setBytes:jobs length:n*sizeof(GroupJob) atIndex:0];
            [enc setBuffer:input offset:0 atIndex:1];
            [enc setBuffer:groupHidden offset:0 atIndex:2];
            [enc setBytes:&shape length:sizeof(shape) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(shape.ff/4,n,1)
                threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:pair.down];
            [enc setBuffer:groupHidden offset:0 atIndex:1];
            [enc setBuffer:groupPartial offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(shape.dim/8,n,1)
                threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:reduceGroup];
            [enc setBuffer:groupPartial offset:0 atIndex:0];
            [enc setBuffer:output offset:0 atIndex:1];
            [enc setBytes:groupWeights length:queued*sizeof(Scores) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(shape.dim/128,queued,1)
                threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc endEncoding];
            if (trace) {
                trace->moe_encode+=q4_clock_ms()-start;
                trace->tiled_experts+=queued;
            }
            finish(cmd);
            for (unsigned t=0;t<queued;++t)
                std::memcpy(destinations[t],(char *)output.contents+t*vectorBytes,vectorBytes);
        }
        // Keep the old ordered path on batches with no matching experts.
        // Verification also runs that path before any slot can be unpinned.
        if (!pairs || verifyGroups) {
            id<MTLCommandBuffer> cmd=[queue commandBuffer];
            for (unsigned t=0;t<queued;++t) {
                size_t off=t*vectorBytes;
                encode(cmd,output,off,l,groupSlots[t],groupWeights[t],off);
            }
            finish(cmd);
            for (unsigned t=0;t<queued;++t) {
                const void * ref=(char *)output.contents+t*vectorBytes;
                if (!pairs) std::memcpy(destinations[t],ref,vectorBytes);
                else if (std::memcmp(destinations[t],ref,vectorBytes))
                    throw std::runtime_error("grouped Metal expert output differs from individual rows");
            }
        }
        if (pairs && !loggedGroup) {
            std::fprintf(stderr,"q4_group: %u rows, %u reused projections%s\n",
                         queued,pairs,verifyGroups?", checking every grouped output bitwise":"");
            loggedGroup=true;
        }
        queued=0;
        collecting=false;
    }
