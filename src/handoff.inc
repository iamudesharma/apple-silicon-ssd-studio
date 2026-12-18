        // Only a single custom node followed by its MTL0 consumer qualifies.
        // The regular scheduler has already allocated this split's input.
        auto * hand=q4_next();
        const bool consuming=hand->encode!=nullptr;
        const bool handoff_enabled=getenv("Q4_HANDOFF")!=nullptr;
        if (!consuming && handoff_enabled && !sched->callback_eval && sched->n_copies==1 &&
                split_id+1<sched->n_splits && split->graph.n_nodes==1 &&
                ggml_backend_dev_type(ggml_backend_get_device(split_backend))==GGML_BACKEND_DEVICE_TYPE_CPU) {
            auto * node=split->graph.nodes[0];
            auto * next=&sched->splits[split_id+1];
            const auto n=node->ne[1];
            const char * batch=n>1 && n<=8 ? getenv("Q4_BATCH_PROJECT") : nullptr;
            const bool narrow=batch && !strcmp(batch,"handoff") && node->op==GGML_OP_CUSTOM &&
                node->ne[0]==2048 && node->ne[2]==1 && node->ne[3]==1 && ggml_is_contiguous(node) &&
                (node->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_node_has_n_uses(&split->graph,0,1) &&
                node->src[0] && node->src[1] && node->src[2] && !node->src[3] &&
                node->src[0]->type==GGML_TYPE_F32 && ggml_are_same_shape(node->src[0],node) &&
                node->src[1]->type==GGML_TYPE_I32 && ggml_nelements(node->src[1])==8*n &&
                node->src[2]->type==GGML_TYPE_F32 && ggml_nelements(node->src[2])==8*n &&
                ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node->src[1]) &&
                ggml_is_contiguous(node->src[2]) && next->graph.n_nodes>0;
            if (node->op==GGML_OP_CUSTOM && node->src[2] && node->type==GGML_TYPE_F32 &&
                    (ggml_nelements(node)==2048 || narrow) &&
                    !strcmp(ggml_backend_name(sched->backends[next->backend_id]),"MTL0")) {
                for (int j=0; j<next->n_inputs; ++j) {
                    if (next->inputs[j]!=node || !sched->hv_tensor_requires_copy[hash_id(node)]) continue;
                    auto * dst=tensor_copy(node,next->backend_id,sched->cur_copy);
                    if (dst && dst->buffer && ggml_is_contiguous(dst) && ggml_nbytes(dst)==ggml_nbytes(node)) {
                        if (narrow) {
                            // The original CPU output will not be filled. Its sole
                            // user must read this precise copy in the next split.
                            bool used=false;
                            for (int k=0;k<next->graph.n_nodes && !used;++k) {
                                auto * op=next->graph.nodes[k];
                                if (!(op->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
                                for (auto * src:op->src) if (src==dst) { used=true; break; }
                            }
                            if (!used || dst->type!=node->type || !ggml_are_same_shape(dst,node)) continue;
                        }
                        hand->source=node;
                        hand->destination=dst;
                    }
                }
            }
        }
