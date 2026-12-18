// A GPU pointer table is a snapshot of one layer's completed shared buffers.
// Only the 8 exact ids chosen by the graph may supply the indirect route.
struct Q4Resident { device const uchar * address[256]; };
struct Q4Selection {
    uint ready, ids[8], pad[3];
    float weights[8];
    device const uchar * expert[8];
};
kernel void q4_select(device const uint * ids [[buffer(0)]],
                      device const float * scores [[buffer(1)]],
                      device const Q4Resident & table [[buffer(2)]],
                      device Q4Selection & pick [[buffer(3)]],
                      device const packed_uint3 * sizes [[buffer(4)]],
                      device packed_uint3 * grids [[buffer(5)]],
                      device const uint * parent [[buffer(6)]],
                      uint i [[thread_position_in_grid]]) {
    // B did no work on a miss. Its router buffers may still alias A's
    // live tensors. Never consume those IDs or issue any dependent work.
    if (!parent[0]) {
        if (i==0) pick.ready=0;
        grids[i]=packed_uint3(0,1,1);
        return;
    }
    uint id=ids[i&7];
    bool valid=id<256 && table.address[min(id,255u)]!=nullptr;
    bool ready=simd_all(valid);
    if (i==0) pick.ready=uint(ready);
    if (i<8) {
        pick.ids[i]=id;
        pick.weights[i]=scores[i];
        pick.expert[i]=table.address[min(id,255u)];
    }
    // On a miss no computation in the second graph may touch a live tensor.
    grids[i]=ready ? sizes[i] : packed_uint3(0,1,1);
}

kernel void q4_cached_gate(device const Q4Selection & pick [[buffer(0)]],
                           device const float4x4 * x [[buffer(1)]],
                           device float * hidden [[buffer(2)]],
                           constant Q4Shape & p [[buffer(3)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]]) {
    device const uchar * slots[8];
    for (uint i=0;i<8;i++) slots[i]=pick.expert[i];
    q4_gate_body(slots,x,hidden,p,group,lane,sg);
}
kernel void q4_cached_down(device const Q4Selection & pick [[buffer(0)]],
                           device const float4x4 * h [[buffer(1)]],
                           device float * y [[buffer(2)]],
                           constant Q4Shape & p [[buffer(3)]],
                           constant float * weights [[buffer(4)]],
                           uint group [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]]) {
    device const uchar * slots[8];
    for (uint i=0;i<8;i++) slots[i]=pick.expert[i];
    q4_down_body(slots,h,y,p,weights,group,lane,sg);
}
