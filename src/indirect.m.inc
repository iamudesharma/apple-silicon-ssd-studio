    struct q4_chain * c=q4_continuation();
    if (c->graph && c->recording) {
        void * buffers[4];
        size_t offsets[4];
        for (int i=0;i<4;++i) {
            struct ggml_tensor * t=c->args[i];
            ggml_backend_buffer_t storage=t->view_src?t->view_src->buffer:t->buffer;
            struct ggml_metal_buffer_id bid=ggml_metal_buffer_get_id(storage->context,t);
            GGML_ASSERT(bid.metal);
            buffers[i]=bid.metal;
            offsets[i]=bid.offs;
        }
        c->encode(c,res->obj,buffers,offsets);
        res->chain=c;
    }
