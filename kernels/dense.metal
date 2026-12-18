// These kernels share the pinned unary library's log1p and math options.
// Input and output are FP32. No change to GGUF weights or matrix reductions.
kernel void q4d_conv(device float * y,device const float * history,device const float * current,
                     device const float4 * weights,uint i [[thread_position_in_grid]]) {
    // One thread per channel, 128 channels per group. Form the four-sample
    // window in registers, returning both SiLU output and new history.
    float4 x=float4(history[3*i],history[3*i+1],history[3*i+2],current[i]);
    float dotp=dot(x,weights[i]);
    y[i]=dotp/(1.f+exp(-dotp));
    y[8192+3*i]=x.y;
    y[8192+3*i+1]=x.z;
    y[8192+3*i+2]=x.w;
}

// A 128-channel GGML RMS row fits one SIMD group of float4 lanes. The
// second reduction in kernel_rms_norm_fuse_impl has a single nonzero
// partial in this case. Keep the norm and trailing scale separate.
inline float4 q4d_rms128(float4 v,float eps) {
    const float sum=simd_sum(dot(v,v));
    const float scale=1.f/sqrt(sum/128.f+eps);
    return v*scale;
}

kernel void q4d_conv_norm(device float * y,device const float * history,
                          device const float * current,device const float4 * weights,
                          constant float2 & params,uint j [[thread_position_in_grid]]) {
    float4 active;
    FOR_UNROLL (ushort c=0;c<4;++c) {
        const uint i=j*4+c;
        const float4 x=float4(history[3*i],history[3*i+1],history[3*i+2],current[i]);
        const float d=dot(x,weights[i]);
        active[c]=d/(1.f+exp(-d));
        y[8192+3*i]=x.y;
        y[8192+3*i+1]=x.z;
        y[8192+3*i+2]=x.w;
    }
    // Q and K each have 16 heads. The remaining 32 V heads need only SiLU.
    if (j<1024) active=q4d_rms128(active,params.x)*params.y;
    ((device float4 *)y)[j]=active;
}

kernel void q4d_gate_norm(device float4 * y,device const float4 * input,
                          device const float4 * weights,device const float4 * z,
                          constant float2 & params,uint j [[thread_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    // Both exchanges are deliberate. The pinned Metal compiler otherwise
    // reassociates the two FP32 products and changes low bits. Each lane
    // weights its neighbor's normalized vector, then gates its own.
    const float4 norm=simd_shuffle_xor(q4d_rms128(input[j],params.x),ushort(1));
    const float4 n=norm*weights[lane^1u];
    y[j]=simd_shuffle_xor(n,ushort(1))*(1.f/(1.f+exp(-z[j])));
}

kernel void q4d_mixer(device float * y,device const float * projection,
                      uint i [[thread_position_in_grid]]) {
    // Combined low-rank projection and four residual injection coefficients.
    if (i>=260) return;
    const float v=projection[i]*0.25f;
    y[i]=i<256 ? v/(1.f+exp(-v)) : v;
}

kernel void q4d_delta(device float * y,device const float * ba,device const float * dt,
                      device const float * a,uint i [[thread_position_in_grid]]) {
    const float b=ba[i];
    const float x=ba[32+i]+dt[i];
    const float s=select(ggml_metal_log1p(precise::exp(x)),x,x>20.f);
    y[i]=1.f/(1.f+exp(-b));
    y[32+i]=s*a[i];
}

kernel void q4d_gate(device float * y,device const float * norm,device const float * z,
                     uint i [[thread_position_in_grid]]) {
    y[i]=norm[i]*(1.f/(1.f+exp(-z[i])));
}

kernel void q4d_shared(device float * y,device const float * down,device const float * gate,
                       uint i [[thread_position_in_grid]]) {
    y[i]=down[i]*(1.f/(1.f+exp(-gate[0])));
}

inline void q4_scatter(device float * y,float value,device const float * residual,
                       device const float * inject,uint i) {
    for (ushort r=0;r<4;++r) {
        float alpha=(1.f/(1.f+exp(-inject[r])))*2.f;
        y[i+r*2048]=value*alpha+residual[i+r*2048];
    }
}

kernel void q4d_post(device float * y,device const float * attention,device const float * residual,
                     device const float * inject,uint i [[thread_position_in_grid]]) {
    q4_scatter(y,attention[i],residual,inject,i);
}

kernel void q4d_ffn(device float * y,device const float * routed,device const float * shared,
                    device const float * residual,device const float * inject,
                    uint i [[thread_position_in_grid]]) {
    q4_scatter(y,routed[i]+shared[i],residual,inject,i);
}
