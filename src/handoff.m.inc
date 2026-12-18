    struct q4_handoff * hand=q4_next();
    if (hand->encode) {
        if (!hand->can_delay) q4_finish_reads(hand);
        struct ggml_tensor * target=hand->destination;
        ggml_backend_buffer_t storage=target->view_src ? target->view_src->buffer : target->buffer;
        struct ggml_metal_buffer_id bid=ggml_metal_buffer_get_id(storage->context,target);
        GGML_ASSERT(bid.metal);
        hand->encode(hand->owner,cmd_buf,res->obj,bid.metal,bid.offs);
        hand->encode=NULL;
    }
