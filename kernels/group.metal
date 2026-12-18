// A job combines one or two occurrences of one pinned packed expert. The
// occurrence number is token*8+rank, so accumulation can keep router order.
struct Q4Job {
    device const uchar * address;
    uint first, second;
};

inline float2 q4_group_project(device const uchar * row, uint i, ushort format,
                               float4x4 a, float4x4 b, bool paired) {
    if (paired) return q4_group_pair(row,i,format,a,b);
    return float2(q4_project(row,i,format,a),0.0f);
}

kernel void q4_group_gate(device const Q4Job * jobs [[buffer(0)]],
                          device const float4x4 * x [[buffer(1)]],
                          device float * h [[buffer(2)]],
                          constant Q4Shape & p [[buffer(3)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]]) {
    const Q4Job job = jobs[group.y];
    bool paired = job.first != job.second;
    uint j = group.x*4 + sg;
    device const uchar * g = job.address + j*p.gateRow;
    device const uchar * u = job.address + p.ff*p.gateRow + j*p.upRow;
    float2 gate = 0, up = 0;
    for (uint i=lane; i<p.dim/16; i+=32) {
        float4x4 a = x[(job.first/8)*(p.dim/16)+i];
        float4x4 b = x[(job.second/8)*(p.dim/16)+i];
        gate += q4_group_project(g,i,q4_gate_type,a,b,paired);
        up   += q4_group_project(u,i,q4_up_type,a,b,paired);
    }
    float g0 = simd_sum(gate.x), u0 = simd_sum(up.x);
    if (!lane) h[job.first*p.ff+j] = g0/(1.0f+exp(-g0))*u0;
    if (paired) {
        float g1 = simd_sum(gate.y), u1 = simd_sum(up.y);
        if (!lane) h[job.second*p.ff+j] = g1/(1.0f+exp(-g1))*u1;
    }
}

kernel void q4_group_down(device const Q4Job * jobs [[buffer(0)]],
                          device const float4x4 * h [[buffer(1)]],
                          device float * partial [[buffer(2)]],
                          constant Q4Shape & p [[buffer(3)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]]) {
    const Q4Job job = jobs[group.y];
    bool paired = job.first != job.second;
    uint j = 2*(group.x*4 + sg);
    device const uchar * row = job.address + (p.gateRow+p.upRow)*p.ff + j*p.downRow;
    float2 acc = 0, other = 0;
    for (uint i=lane; i<p.ff/16; i+=32) {
        float4x4 a = h[job.first*(p.ff/16)+i];
        float4x4 b = h[job.second*(p.ff/16)+i];
        acc   += q4_group_project(row,i,q4_down_type,a,b,paired);
        other += q4_group_project(row+p.downRow,i,q4_down_type,a,b,paired);
    }
    float y0 = simd_sum(acc.x), y1 = simd_sum(other.x);
    if (!lane) {
        partial[job.first*p.dim+j] = y0;
        partial[job.first*p.dim+j+1] = y1;
    }
    if (paired) {
        float z0 = simd_sum(acc.y), z1 = simd_sum(other.y);
        if (!lane) {
            partial[job.second*p.dim+j] = z0;
            partial[job.second*p.dim+j+1] = z1;
        }
    }
}

kernel void q4_group_reduce(device const float * partial [[buffer(0)]],
                            device float * y [[buffer(1)]],
                            constant float * weights [[buffer(2)]],
                            uint2 pos [[thread_position_in_grid]]) {
    float acc = 0;
    for (uint e=0; e<8; ++e) {
        uint i = pos.y*8+e;
        acc += partial[i*2048+pos.x]*weights[i];
    }
    y[pos.y*2048+pos.x] = acc;
}
