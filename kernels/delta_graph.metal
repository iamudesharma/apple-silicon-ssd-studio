    // Specialized for Qwen4 text decoding and sequential prefill. Fall through
    // to ggml for multi-snapshot, vector gates or other head widths.
    // A contiguous GGML row may still have padding between tokens or heads.
    // Keep the scalar implementation for strides not expressible in float4s.
    if (NSG == 4 && S_v == 128 && G == 1 && K == 1 &&
        ((args.nb01 | args.nb02 | args.nb03 | args.nb11 | args.nb12 | args.nb13 |
          args.nb61 | args.nb62 | args.nb63) & 15) == 0) {
        device const float4 * q4q = (device const float4 *)(q+i23*args.nb03+i01*args.nb01);
        device const float4 * q4k = (device const float4 *)(k+i23*args.nb13+i11*args.nb11);
        device const float * q4v = (device const float *)(v+i23*args.nb23+i21*args.nb21);
        device const float * q4g = (device const float *)g;
        device const float * q4b = (device const float *)b;
        float4 state4 = ((device const float4 *)s_ptr)[tx];
        uint count = args.ne22*args.ne21*128*args.ne23;
        device float * target = args.nb_out ? (device float *)dst_fuse : (device float *)dst+count;
        device float4 * out_state = (device float4 *)(target+state_in_base);
        // Restore only the verified prefix. Preserve the normal decode reduction
        // order even when the pending K/V/gate rows have a different stride.
        if (FC_gated_delta_net_rep) {
            int accepted = ((device const int *)n_rep)[i23];
            device const char * keys = pk + i23*args.nb63 + i11*args.nb61;
            device const char * vals = pv + i23*args.nb73 + i21*args.nb71;
            device const char * gates = pgb + i23*args.nb83 + i21*args.nb81;
            for (int j=0; j<accepted; ++j) {
                float4 key = ((device const float4 *)(keys+j*args.nb62))[tx];
                float val = ((device const float *)(vals+j*args.nb72))[i20];
                float decay = *(device const float *)(gates+j*args.nb82);
                float beta = *(device const float *)(gates+(args.n_pend+j)*args.nb82);
                q4_delta_step(state4,float4(0.f),key,val,decay,beta);
            }
            // The verifier may ask to keep the prefix as the next rollback base.
            if (args.keep) out_state[tx] = state4;
        }
        for (uint t=0; t<uint(args.ne22); ++t) {
            uint index = (i23*args.ne22+t)*args.ne21+i21;
            float score = q4_delta_step(state4,q4q[tx],q4k[tx],q4v[i20],q4g[index],q4b[index]);
            if (tx == 0) ((device float *)dst)[index*128+i20] = score;
            q4q += args.ns02/4;
            q4k += args.ns12/4;
            q4v += args.ns22;
        }
        if (!(FC_gated_delta_net_rep && args.keep)) out_state[tx] = state4;
        return;
    }
