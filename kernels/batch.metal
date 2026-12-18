// A row keeps all eight experts in router order. The host holds these
// buffers pinned and declares the indirect reads on the compute encoder.
struct Q4BatchSlots {
    device const uchar * expert[8];
};

kernel void q4_batch_gate(device const Q4BatchSlots * rows [[buffer(0)]],
                          device const float4x4 * x [[buffer(1)]],
                          device float * hidden [[buffer(2)]],
                          constant Q4Shape & p [[buffer(3)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]]) {
    // A gate workgroup needs one pointer. Rebase the hidden slice and
    // pass local rank zero so the single-row dot products stay identical.
    device const uchar * slot[] = {rows[group.z].expert[group.y]};
    q4_gate_body(slot, x + group.z*(p.dim/16), hidden + (group.z*8+group.y)*p.ff,
                 p, uint2(group.x,0), lane, sg);
}

kernel void q4_batch_down(device const Q4BatchSlots * rows [[buffer(0)]],
                          device const float4x4 * hidden [[buffer(1)]],
                          device float * y [[buffer(2)]],
                          constant Q4Shape & p [[buffer(3)]],
                          constant float * weights [[buffer(4)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]]) {
    device const uchar * slots[8];
    for (uint i=0; i<8; ++i) slots[i]=rows[group.y].expert[i];
    q4_down_body(slots, hidden + group.y*8*(p.ff/16), y + group.y*p.dim,
                 p, weights + group.y*8, group.x, lane, sg);
}
