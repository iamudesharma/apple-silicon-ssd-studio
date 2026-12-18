// One 32-lane SIMD group owns a transposed row of the FP32 128x128 state.
// Q/K already include the model's L2 normalization. Apply decay before the
// innovation, then query the updated memory. No device round-trip per token.
inline float q4_delta_step(thread float4 & row, float4 q, float4 k,
                           float v, float log_decay, float beta) {
    row *= exp(log_decay);
    float residual = (v - simd_sum(dot(row,k)))*beta;
    row = fma(k,float4(residual),row);
    return simd_sum(dot(row,q))*0.08838834764831845f;
}
