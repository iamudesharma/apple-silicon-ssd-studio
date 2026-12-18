inline float q4_q8_partial(device const block_q8_0 & block,uint qoff,float4 lo,float4 hi) {
    // Q8_0 has a two-byte scale. Keep the reads two-byte aligned.
    device const ushort * src=(device const ushort *)(block.qs+qoff);
    char4 a=as_type<char4>(ushort2(src[0],src[1]));
    char4 c=as_type<char4>(ushort2(src[2],src[3]));
    float v=0;
    FOR_UNROLL (ushort i=0;i<4;++i) v+=float(a[i])*lo[i];
    FOR_UNROLL (ushort i=0;i<4;++i) v+=float(c[i])*hi[i];
    return v*float(block.d);
}

// Single-token Q8_0. Use the original four SIMD partial sums per row.
// Only the four participating lanes read the results, so the other
// 28 lanes need no shared-memory initialization or extra barrier.
template<short Rows>
inline void q4_q8_mv(constant ggml_metal_kargs_mul_mv & args,device const char * weights,
                     device const char * input,device char * dest,threadgroup char * scratch,
                     uint group,ushort lane,ushort sg) {
    const uint r0=group*Rows;
    const uint nb=args.ne00/32;
    const uint qoff=8*(lane&3);
    float sums[Rows]={};
    for (uint b=sg*8+(lane>>2);b<nb;b+=32) {
        device const float4 * y=(device const float4 *)input+8*b+qoff/4;
        float4 lo=y[0], hi=y[1];
        FOR_UNROLL (short j=0;j<Rows;++j) {
            device const block_q8_0 & block=((device const block_q8_0 *)(weights+(r0+j)*args.nb01))[b];
            sums[j]+=q4_q8_partial(block,qoff,lo,hi);
        }
    }
    threadgroup float * partial=(threadgroup float *)scratch;
    FOR_UNROLL (short j=0;j<Rows;++j) {
        float value=simd_sum(sums[j]);
        if (lane==0) partial[4*j+sg]=value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg==0) {
        FOR_UNROLL (short j=0;j<Rows;++j) {
            float value=simd_sum(lane<4 ? partial[4*j+lane] : 0.f);
            if (lane==0) ((device float *)dest)[r0+j]=value;
        }
    }
}

// 512 -> 2048 shared down projection. Match the four partial sums in
// q4_q8_mv<4>. Each SIMD group finishes one row and four residual streams.
kernel void q4d_finish(device float * y,device const float * routed,
                       device const block_q8_0 * weights,device const float4 * hidden,
                       device const float * gate,device const float * residual,
                       device const float * inject,uint group [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[16];
    const uint r0=group*4;
    const uint qoff=8*(lane&3);
    const uint b=sg*8+(lane>>2);
    float4 lo=0.f,hi=0.f;
    if (b<16) {
        lo=hidden[8*b+qoff/4];
        hi=hidden[8*b+qoff/4+1];
    }
    FOR_UNROLL (ushort j=0;j<4;++j) {
        float local=b<16 ? q4_q8_partial(weights[(r0+j)*16+b],qoff,lo,hi) : 0.f;
        float part=simd_sum(local);
        if (lane==0) partial[4*j+sg]=part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row=r0+sg;
    float value=simd_sum(lane<4 ? partial[sg*4+lane] : 0.f);
    // Broadcast the rounded gated product before adding the routed result.
    float gated=simd_sum(lane==0 ? value*(1.f/(1.f+exp(-gate[0]))) : 0.f);
    if (lane<4) {
        float alpha=(1.f/(1.f+exp(-inject[lane])))*2.f;
        uint index=row+2048*lane;
        y[index]=(routed[row]+gated)*alpha+residual[index];
    }
}

// The shared expert has two 2048 -> 512 projections on the same input.
// A group computes two rows from both matrices and emits just the SwiGLU.
kernel void q4d_swiglu(device float * y,device const block_q8_0 * gate,
                       device const block_q8_0 * up,device const float4 * x,
                       uint group [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[16];
    const uint qoff=(lane&3)*8;
    const uint r0=group*2;
    float g[2]={},u[2]={};
    for (uint b=sg*8+(lane>>2);b<64;b+=32) {
        uint index=b*8+qoff/4;
        float4 lo=x[index],hi=x[index+1];
        FOR_UNROLL (short j=0;j<2;++j) {
            uint row=(r0+j)*64+b;
            g[j]+=q4_q8_partial(gate[row],qoff,lo,hi);
            u[j]+=q4_q8_partial(up[row],qoff,lo,hi);
        }
    }
    FOR_UNROLL (short j=0;j<2;++j) {
        float a=simd_sum(g[j]), b=simd_sum(u[j]);
        if (lane==0) {
            partial[4*j+sg]=a;
            partial[4*j+sg+8]=b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg<2) {
        float a=simd_sum(lane<4 ? partial[4*sg+lane] : 0.f);
        float b=simd_sum(lane<4 ? partial[4*sg+lane+8] : 0.f);
        if (lane==0) y[r0+sg]=(a/(1.f+exp(-a)))*b;
    }
}
