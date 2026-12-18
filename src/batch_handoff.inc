    // This is separate from queued: flush() handles CPU destinations only.
    // The engine owns each slot until retire() has fenced the graph command.
    unsigned handoffRows=0;

    static void prependBatch(void * ctx,void * cb,void * enc,void * buffer,size_t offset) {
        auto & self=*static_cast<M1 *>(ctx);
        const unsigned rows=self.handoffRows;
        GGML_ASSERT(rows>=2 && rows<=PromptDepth && cb && enc && buffer && !self.submitted);
        self.submitted=(__bridge id<MTLCommandBuffer>)cb;
        self.encodeBatch((__bridge id<MTLComputeCommandEncoder>)enc,
                         (__bridge id<MTLBuffer>)buffer,offset,self.groupLayer,
                         self.groupSlots,self.groupWeights,rows);
        self.handoffRows=0;
        if (auto * p=q4_prof()) {
            p->combined+=rows;
            ++p->batch_handoffs;
            p->batch_handoff_rows+=rows;
        }
    }

    bool tryBatchHandoff(const Layer & l,const Group * slots,const float * x,
                         const Scores * scores,float * out,unsigned rows) override {
        if (!batchHandoff || rows<2 || rows>PromptDepth || rows>batchRows ||
                l.gate.cols!=2048 || l.gate.rows!=512 || !batchPipelines.count(key(l))) return false;
        if (submitted || queued || handoffRows) throw std::runtime_error("overlapping batch handoff");
        auto * hand=q4_next();
        auto * src=hand->source;
        auto * dst=hand->destination;
        if (!src || !dst || src->data!=out || !src->src[0] || src->src[0]->data!=x ||
                src->type!=GGML_TYPE_F32 || dst->type!=GGML_TYPE_F32 ||
                src->ne[0]!=2048 || src->ne[1]!=rows || !ggml_are_same_shape(src,dst) ||
                ggml_nbytes(src)!=rows*vectorBytes || ggml_nbytes(dst)!=rows*vectorBytes ||
                !ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) return false;
        if (hand->encode || hand->join_reads) throw std::runtime_error("nonempty routed handoff");
        std::memcpy(input.contents,x,rows*vectorBytes);
        groupLayer=l;
        std::copy_n(slots,rows,groupSlots);
        std::copy_n(scores,rows,groupWeights);
        handoffRows=rows;
        hand->owner=this;
        hand->encode=&prependBatch;
        return true;
    }
