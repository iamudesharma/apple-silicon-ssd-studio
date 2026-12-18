                struct q4_chain * stages[]={q4_continuation(),q4_extension()};
                for (int stage=0;stage<2;++stage) {
                    struct q4_chain * c=stages[stage];
                    if (!c->graph || i0!=0 || i1!=gf->n_nodes) break;
                    // Each encoder consumes the preceding graph's selected
                    // IDs. A failed first test also disables the second.
                    c->recording=1;
                    ggml_metal_op_t second=ggml_metal_op_init(ctx->dev,cmd_buf,c->graph,ctx->finfo,
                        0,c->graph->n_nodes,ctx->use_concurrency,false,ctx->debug_graph);
                    for (int idx=0;idx<ggml_metal_op_n_nodes(second);) {
                        int used=ggml_metal_op_encode(second,idx);
                        GGML_ASSERT(used>0);
                        idx+=used;
                    }
                    ggml_metal_op_free(second);
                    c->recording=0;
                }
