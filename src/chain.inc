        // Inspect MTL(A) -> CPU(top-8) -> MTL(B). Only B's routed input
        // may need a copy. The zero-work path must leave A's live outputs
        // intact for the normal scheduler if even one expert is absent.
        auto * chain=q4_continuation();
        auto * extension=q4_extension();
        *extension={};
        auto prepare_continuation=[&](q4_chain * chain,int base) {
            chain->graph=nullptr;
            if (chain->plan && handoff_enabled && !sched->callback_eval &&
                sched->n_copies==1 && base+2<sched->n_splits && splits[base].graph.n_nodes<256 &&
                !strcmp(ggml_backend_name(split_backend),"MTL0")) {
                auto & r=splits[base+1];
                auto & b=splits[base+2];
                if (r.graph.n_nodes==1 && r.n_inputs==3 && b.backend_id==split_backend_id &&
                    b.n_inputs==1 && b.graph.n_nodes>0 && b.graph.n_nodes<180 &&
                    r.graph.nodes[0]->op==GGML_OP_CUSTOM && b.inputs[0]==r.graph.nodes[0] &&
                    ggml_backend_dev_type(ggml_backend_get_device(sched->backends[r.backend_id]))==GGML_BACKEND_DEVICE_TYPE_CPU) {
                    auto * routed=r.graph.nodes[0];
                    struct ggml_custom_op_params params;
                    memcpy(&params,routed->op_params,sizeof(params));
                    bool usable=params.fun==chain->routed && ggml_nelements(routed)==2048 &&
                        sched->hv_tensor_requires_copy[hash_id(routed)];
                    for (int j=0; j<3 && usable; ++j) {
                        auto * input=r.inputs[j];
                        usable=ggml_backend_sched_get_tensor_backend(sched,input)==split_backend &&
                            sched->hv_tensor_requires_copy[hash_id(input)] &&
                            tensor_copy(input,r.backend_id,sched->cur_copy)==routed->src[j] &&
                            input->type==(j==1 ? GGML_TYPE_I32 : GGML_TYPE_F32) &&
                            ggml_nelements(input)==(j==0 ? 2048 : 8) && ggml_is_contiguous(input);
                        chain->args[j]=input;
                    }
                    if (usable) {
                        auto * dst=tensor_copy(routed,split_backend_id,sched->cur_copy);
                        if (dst && dst->buffer && ggml_is_contiguous(dst) && ggml_nbytes(dst)==8192 &&
                             chain->plan(chain,params.userdata,0)) {
                            chain->graph=&b.graph;
                            chain->node=params.userdata;
                            chain->args[3]=dst;
                            chain->count=0;
                            chain->fusions=chain->eliminated=0;
                            chain->tiled_experts=chain->tiled_dense=chain->quad_mixers=0;
                        }
                    }
                }
            }
        };
        prepare_continuation(chain,split_id);
        if (chain->graph && getenv("Q4_TRIPLE")) {
            extension->plan=chain->plan;
            extension->routed=chain->routed;
            extension->second=1;
            prepare_continuation(extension,split_id+2);
        }
