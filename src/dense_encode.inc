        case GGML_OP_CUSTOM: {
            const char * name=ggml_internal_op_id(node);
            GGML_ASSERT(name && !strncmp(name,"q4d_",4));
            auto pipeline=ggml_metal_library_get_pipeline(ctx->lib,name);
            if (!pipeline.pipeline) pipeline=ggml_metal_library_compile_pipeline(ctx->lib,name,name,nullptr);
            ggml_metal_encoder_set_pipeline(ctx->enc,pipeline);
            ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node),0);
            for (int j=0;node->src[j];++j)
                ggml_metal_encoder_set_buffer(ctx->enc,ggml_metal_get_buffer_id(node->src[j]),j+1);
            const bool conv_norm=!strcmp(name,"q4d_conv_norm");
            const bool gate_norm=!strcmp(name,"q4d_gate_norm");
            if (conv_norm || gate_norm) {
                ggml_metal_encoder_set_bytes(ctx->enc,node->op_params+GGML_INTERNAL_OP_PARAMS,2*sizeof(float),4);
            }
            const int n=conv_norm ? 8192/4 : gate_norm ? 4096/4 :
                        !strcmp(name,"q4d_delta") ? 32 : !strcmp(name,"q4d_gate") ? 4096 : int(node->ne[0]);
            const int width=n==32 ? 32 : 128;
            const bool swiglu=!strcmp(name,"q4d_swiglu");
            const bool finish=!strcmp(name,"q4d_finish");
            ggml_metal_encoder_dispatch_threadgroups(ctx->enc,finish ? 512 : swiglu ? 256 : (n+width-1)/width,1,1,width,1,1);
            if (auto * trace=q4_prof()) {
                unsigned saved=finish ? 6 : conv_norm || !strcmp(name,"q4d_ffn") || !strcmp(name,"q4d_delta") ? 3 :
                              (gate_norm || !strcmp(name,"q4d_post") || swiglu) ? 2 : 1;
                auto * c=q4_continuation();
                if (finish) ++(c->recording ? c->tiled_dense : trace->tiled_dense);
                if (c->recording) { ++c->fusions; c->eliminated+=saved; }
                else { ++trace->fusions; trace->eliminated+=saved; }
            }
        } break;
