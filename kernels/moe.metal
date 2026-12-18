// The build inlines the pinned GGML block definitions and Metal dequantizers.
// Each lane expands 16 weights into registers. Format selection is specialized
// per layer at pipeline creation, not branched on for each decoded block.
constant bool q4_vector_iq [[function_constant(3)]];
constant ushort q4_gate_type [[function_constant(0)]];
constant ushort q4_up_type   [[function_constant(1)]];
constant ushort q4_down_type [[function_constant(2)]];

inline float4x4 q4_unpack(device const uchar * row, uint i, ushort format) {
    float4x4 m;
#define Q4_CASE(id, name, groups) case id: dequantize_##name((device const block_##name *)row + i/groups,short(i%groups),m); break
    switch (format) {
        Q4_CASE(2,q4_0,2);
        Q4_CASE(8,q8_0,2);
        Q4_CASE(10,q2_K,16);
        Q4_CASE(11,q3_K,16);
        Q4_CASE(12,q4_K,16);
        Q4_CASE(13,q5_K,16);
        Q4_CASE(14,q6_K,16);
        Q4_CASE(16,iq2_xxs,16);
        Q4_CASE(17,iq2_xs,16);
        Q4_CASE(18,iq3_xxs,16);
        Q4_CASE(19,iq1_s,16);
        Q4_CASE(20,iq4_nl,2);
        Q4_CASE(21,iq3_s,16);
        Q4_CASE(22,iq2_s,16);
        Q4_CASE(23,iq4_xs,16);
        Q4_CASE(29,iq1_m,16);
        default: m = float4x4(NAN); // host rejects unsupported types at startup
    }
#undef Q4_CASE
    return m;
}
struct Q4Shape { uint dim, ff, gateRow, upRow, downRow; };
#define SLOT_ARGS device const uchar * e0 [[buffer(0)]], device const uchar * e1 [[buffer(1)]], \
                  device const uchar * e2 [[buffer(2)]], device const uchar * e3 [[buffer(3)]], \
                  device const uchar * e4 [[buffer(4)]], device const uchar * e5 [[buffer(5)]], \
                  device const uchar * e6 [[buffer(6)]], device const uchar * e7 [[buffer(7)]]
#define SLOT_LIST {e0,e1,e2,e3,e4,e5,e6,e7}

inline float q4_dot16(float4x4 w, float4x4 x) {
    return dot(w[0],x[0])+dot(w[1],x[1])+dot(w[2],x[2])+dot(w[3],x[3]);
}

inline float q4_project(device const uchar * row, uint i, ushort format, float4x4 x) {
    if (q4_projection && (format==16 || format==17 || format==22 || format==18))
        return q4_packed_dot(row,i,format,x,q4_vector_iq);
    if (q4_vector_iq && (format==16 || format==17 || format==22 || format==18)) return q4_iq_dot(row,i,format,x);
    return q4_dot16(q4_unpack(row,i,format),x);
}

inline void q4_gate_body(device const uchar * thread * slots, device const float4x4 * x,
                        device float * hidden, constant Q4Shape & p, uint2 group, ushort lane, ushort sg) {
    const uint rows=q4_projection ? 2 : 1;
    uint j = (group.x*4+sg)*rows;
    if (j>=p.ff) return;
    device const uchar * g = slots[group.y]+j*p.gateRow;
    device const uchar * u = slots[group.y]+p.ff*p.gateRow+j*p.upRow;
    float gate = 0, up = 0, gate1 = 0, up1 = 0;
    for (uint i=lane; i<p.dim/16; i+=32) {
        float4x4 a = x[i];
        gate += q4_project(g,i,q4_gate_type,a);
        up   += q4_project(u,i,q4_up_type,a);
        if (rows==2) {
            gate1+=q4_project(g+p.gateRow,i,q4_gate_type,a);
            up1+=q4_project(u+p.upRow,i,q4_up_type,a);
        }
    }
    gate = simd_sum(gate);
    up = simd_sum(up);
    if (lane==0) hidden[group.y*p.ff+j] = gate/(1.0f+exp(-gate))*up;
    if (rows==2) {
        gate1=simd_sum(gate1);
        up1=simd_sum(up1);
        if (lane==0) hidden[group.y*p.ff+j+1]=gate1/(1.0f+exp(-gate1))*up1;
    }
}

kernel void q4_gate_up(SLOT_ARGS,
                       device const float4x4 * x [[buffer(8)]],
                       device float * hidden [[buffer(9)]],
                       constant Q4Shape & p [[buffer(10)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]]) {
    device const uchar * slots[] = SLOT_LIST;
    q4_gate_body(slots,x,hidden,p,group,lane,sg);
}

// Fuse the projection, all eight route weights and the reduction. Exactly
// one writer per output channel, independent of I/O completion order.
inline void q4_down_body(device const uchar * thread * slots, device const float4x4 * h,
                         device float * y,constant Q4Shape & p,constant float * weights,
                         uint group,ushort lane,ushort sg) {
    const uint rows=q4_projection ? 2 : 1;
    const uint width=q4_projection ? 8 : 4;
    uint j=(group*width+sg)*rows;
    if (j>=p.dim) return;
    uint offset = (p.gateRow+p.upRow)*p.ff+j*p.downRow;
    float acc = 0,acc1 = 0;
    for (uint e=0; e<8; ++e) {
        float partial=0,other=0;
        for (uint i=lane; i<p.ff/16; i+=32) {
            float4x4 a=h[e*p.ff/16+i];
            partial+=q4_project(slots[e]+offset,i,q4_down_type,a);
            if (rows==2) other+=q4_project(slots[e]+offset+p.downRow,i,q4_down_type,a);
        }
        acc += simd_sum(partial)*weights[e];
        if (rows==2) acc1+=simd_sum(other)*weights[e];
    }
    if (!lane) {
        y[j]=acc;
        if (rows==2) y[j+1]=acc1;
    }
}

kernel void q4_down(SLOT_ARGS,
                    device const float4x4 * h [[buffer(8)]],
                    device float * y [[buffer(9)]],
                    constant Q4Shape & p [[buffer(10)]],
                    constant float * weights [[buffer(11)]],
                    uint group [[threadgroup_position_in_grid]],
                    ushort lane [[thread_index_in_simdgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]]) {
    device const uchar * slots[] = SLOT_LIST;
    q4_down_body(slots,h,y,p,weights,group,lane,sg);
}

// Runs the same SIMD step used by the graph for the parity test.
kernel void q4_delta_check(device float4 * s [[buffer(0)]],
                           device const float * x [[buffer(1)]],
                           device float * out [[buffer(2)]],
                           uint row [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    float4 r = s[row*32+lane];
    for (uint t=0; t<16; ++t) {
        device const float * p = x+388*t;
        float y = q4_delta_step(r, ((device const float4 *)p)[lane],
                    ((device const float4 *)p)[32+lane], p[256+row],p[384],p[385]);
        if (!lane) out[128*t+row] = y;
    }
    s[row*32+lane] = r;
}

// Eight SIMD groups project one output row concurrently. Only lane zero
// stores each dot product. Retain the original expert accumulation order.
kernel void q4_down_parallel(SLOT_ARGS,
                    device const float4x4 * h [[buffer(8)]],
                    device float * y [[buffer(9)]],
                    constant Q4Shape & p [[buffer(10)]],
                    constant float * weights [[buffer(11)]],
                    uint row [[threadgroup_position_in_grid]],
                    ushort lane [[thread_index_in_simdgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]]) {
    device const uchar * slots[] = SLOT_LIST;
    threadgroup float partials[8];
    const uint offset=(p.gateRow+p.upRow)*p.ff+row*p.downRow;
    float dotp=0;
    for (uint i=lane; i<p.ff/16; i+=32)
        dotp+=q4_project(slots[sg]+offset,i,q4_down_type,h[sg*p.ff/16+i]);
    dotp=simd_sum(dotp);
    if (!lane) partials[sg]=dotp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && !lane) {
        float acc=0;
        for (uint e=0;e<8;++e) acc+=partials[e]*weights[e];
        y[row]=acc;
    }
}
