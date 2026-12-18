// Keep the four SIMD partials of the narrow Q8_0 matvec. Each lane reads
// eight signed weights once for adjacent verification positions.
kernel void kernel_mul_mv_q8_0_f32_q4v(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device char * dst,
        threadgroup char * scratch [[threadgroup(0)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint rows = N_R0_Q8_0;
    const uint first = group.x*rows;
    const uint col = 2*group.y;
    const bool second = col+1 < uint(args.ne11);
    const uint n = args.ne00 / QK8_0;
    const uint q = 8*(lane&3);
    device const float4 * x = (device const float4 *)(src1+col*args.nb11);
    device const float4 * y = second ? x + args.ne00/4 : x;
    float2 sums[rows] = {};
    for (uint b=sg*8+(lane>>2); b<n; b+=32) {
        uint offset = 8*b+q/4;
        float4 x0=x[offset], x1=x[offset+1];
        float4 y0=y[offset], y1=y[offset+1];
        FOR_UNROLL (ushort row=0; row<rows; ++row) {
            device const block_q8_0 & block = ((device const block_q8_0 *)(src0+(first+row)*args.nb01))[b];
            // Q8 blocks begin with a two-byte scale. Only assume ushort alignment.
            device const ushort * p = (device const ushort *)(block.qs+q);
            char4 lo = as_type<char4>(ushort2(p[0],p[1]));
            char4 hi = as_type<char4>(ushort2(p[2],p[3]));
            float2 v = 0.f;
            FOR_UNROLL (ushort i=0; i<4; ++i) v += float(lo[i])*float2(x0[i],y0[i]);
            FOR_UNROLL (ushort i=0; i<4; ++i) v += float(hi[i])*float2(x1[i],y1[i]);
            sums[row] += v*float(block.d);
        }
    }
    threadgroup float2 * partial = (threadgroup float2 *)scratch;
    FOR_UNROLL (ushort row=0; row<rows; ++row) {
        float2 t = float2(simd_sum(sums[row].x), simd_sum(sums[row].y));
        if (!lane) partial[4*row+sg] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        device float * out = (device float *)dst + col*args.ne0 + first;
        FOR_UNROLL (ushort row=0; row<rows; ++row) {
            float2 t = lane < 4 ? partial[4*row+lane] : float2(0.f);
            float total0 = simd_sum(t.x), total1 = simd_sum(t.y);
            if (!lane) {
                out[row] = total0;
                if (second) out[args.ne0+row] = total1;
            }
        }
    }
}
