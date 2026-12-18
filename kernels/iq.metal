// Select independent row tiles without changing the dot product order.
constant bool q4_projection [[function_constant(4)]];

// IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS cover all routed matrices in the
// pinned pair. Fetch each group of four magnitudes as one word, XOR sign
// bits directly into the activation and apply the group scale only once.
inline float q4_signed4(uint table, uint sign, float4 x) {
    const uint4 mask = ((uint4(sign) >> uint4(0,1,2,3)) & 1u) << 31;
    return dot(float4(as_type<uchar4>(table)),as_type<float4>(as_type<uint4>(x)^mask));
}
inline float q4_signed8(ulong table, uint sign, float4 lo, float4 hi) {
    uint2 pair = as_type<uint2>(table);
    return q4_signed4(pair.x,sign,lo) + q4_signed4(pair.y,sign>>4,hi);
}
inline float q4_iq_dot(device const uchar * row, uint i, ushort type, float4x4 x) {
    uint block = i >> 4;
    uint j = i & 15, sub = j >> 1, half_index = j & 1;
    uint s0, s1;
    ulong g0, g1;
    float factor;
    if (type == 16) {
        device const block_iq2_xxs & b = ((device const block_iq2_xxs *)row)[block];
        device const ushort * p = b.qs + 4*sub;
        uint pair = p[half_index];
        uint aux = uint(p[2]) | (uint(p[3])<<16);
        uint signs = aux >> (14*half_index);
        s0 = ksigns_iq2xs[signs&127];
        s1 = ksigns_iq2xs[(signs>>7)&127];
        g0 = iq2xxs_grid[pair&255];
        g1 = iq2xxs_grid[pair>>8];
        factor = float(b.d)*(0.5f+float(aux>>28))*0.25f;
    } else if (type == 17) {
        device const block_iq2_xs & b = ((device const block_iq2_xs *)row)[block];
        uint a = b.qs[2*j], c = b.qs[2*j+1];
        g0 = iq2xs_grid[a&511];
        g1 = iq2xs_grid[c&511];
        s0 = ksigns_iq2xs[a>>9];
        s1 = ksigns_iq2xs[c>>9];
        factor = float(b.d)*(0.5f+float((b.scales[sub]>>(4*half_index))&15))*0.25f;
    } else if (type == 22) {
        device const block_iq2_s & b = ((device const block_iq2_s *)row)[block];
        uint hi = b.qh[sub]>>(4*half_index);
        g0 = iq2s_grid[b.qs[2*j]   | ((hi&3)<<8)];
        g1 = iq2s_grid[b.qs[2*j+1] | (((hi>>2)&3)<<8)];
        s0 = b.qs[32+2*j];
        s1 = b.qs[33+2*j];
        factor = float(b.d)*(0.5f+float((b.scales[sub]>>(4*half_index))&15))*0.25f;
    } else {
        device const block_iq3_xxs & b = ((device const block_iq3_xxs *)row)[block];
        device const ushort * p = (device const ushort *)(b.qs + 64 + sub*4);
        uint aux = uint(p[0]) | (uint(p[1])<<16);
        uint signs = aux >> (14*half_index);
        s0 = ksigns_iq2xs[signs&127];
        s1 = ksigns_iq2xs[(signs>>7)&127];
        device const uchar * q = b.qs + 4*j;
        factor = float(b.d)*(0.5f+float(aux>>28))*0.5f;
        return factor*(q4_signed4(iq3xxs_grid[q[0]],s0,x[0])+q4_signed4(iq3xxs_grid[q[1]],s0>>4,x[1])
                     + q4_signed4(iq3xxs_grid[q[2]],s1,x[2])+q4_signed4(iq3xxs_grid[q[3]],s1>>4,x[3]));
    }
    return factor*(q4_signed8(g0,s0,x[0],x[1])+q4_signed8(g1,s1,x[2],x[3]));
}

// GGML's IQ2 and IQ3 grids only contain positive magnitudes in [4,62].
// Two's-complement negation of a selected byte cannot carry into its
// neighbor. Convert the four already signed values with one char4 load.
inline float4 q4_signed_bytes(uint grid, uint mask) {
    return float4(as_type<char4>((grid ^ mask) + (mask & 0x01010101u)));
}
inline uint q4_sign_mask(uint nibble) {
    return (((nibble & 15u)*0x00204081u) & 0x01010101u)*255u;
}
inline float q4_packed_dot(device const uchar * row,uint i,ushort type,float4x4 x,bool post) {
    uint block=i>>4, j=i&15, sub=j>>1, side=j&1;
    uint2 a,b,s,t;
    float d;
    if (type==16) {
        device const block_iq2_xxs & q=((device const block_iq2_xxs *)row)[block];
        device const ushort * p=q.qs+4*sub;
        uint pair=p[side], aux=uint(p[2])|(uint(p[3])<<16);
        uint signs=aux>>(14*side);
        a=as_type<uint2>(iq2xxs_grid[pair&255]);
        b=as_type<uint2>(iq2xxs_grid[pair>>8]);
        s=as_type<uint2>(ksigns64[signs&127]);
        t=as_type<uint2>(ksigns64[(signs>>7)&127]);
        d=float(q.d)*(0.5f+float(aux>>28))*0.25f;
    } else if (type==17) {
        device const block_iq2_xs & q=((device const block_iq2_xs *)row)[block];
        uint lo=q.qs[2*j], hi=q.qs[2*j+1];
        a=as_type<uint2>(iq2xs_grid[lo&511]);
        b=as_type<uint2>(iq2xs_grid[hi&511]);
        s=as_type<uint2>(ksigns64[lo>>9]);
        t=as_type<uint2>(ksigns64[hi>>9]);
        d=float(q.d)*(0.5f+float((q.scales[sub]>>(side*4))&15))*0.25f;
    } else if (type==22) {
        device const block_iq2_s & q=((device const block_iq2_s *)row)[block];
        uint hi=q.qh[sub]>>(4*side);
        a=as_type<uint2>(iq2s_grid[q.qs[2*j]|((hi&3)<<8)]);
        b=as_type<uint2>(iq2s_grid[q.qs[2*j+1]|(((hi>>2)&3)<<8)]);
        uint loSign=q.qs[32+2*j],hiSign=q.qs[33+2*j];
        s=uint2(q4_sign_mask(loSign),q4_sign_mask(loSign>>4));
        t=uint2(q4_sign_mask(hiSign),q4_sign_mask(hiSign>>4));
        d=float(q.d)*(0.5f+float((q.scales[sub]>>(side*4))&15))*0.25f;
    } else {
        device const block_iq3_xxs & q=((device const block_iq3_xxs *)row)[block];
        device const ushort * p=(device const ushort *)(q.qs+64+4*sub);
        uint aux=uint(p[0])|(uint(p[1])<<16), signs=aux>>(14*side);
        device const uchar * v=q.qs+4*j;
        a=uint2(iq3xxs_grid[v[0]],iq3xxs_grid[v[1]]);
        b=uint2(iq3xxs_grid[v[2]],iq3xxs_grid[v[3]]);
        s=as_type<uint2>(ksigns64[signs&127]);
        t=as_type<uint2>(ksigns64[(signs>>7)&127]);
        d=float(q.d)*(0.5f+float(aux>>28))*0.5f;
    }
    float4 w0=q4_signed_bytes(a.x,s.x),w1=q4_signed_bytes(a.y,s.y);
    float4 w2=q4_signed_bytes(b.x,t.x),w3=q4_signed_bytes(b.y,t.y);
    // Match the previous Metal path's two FP32 evaluation orders exactly.
    if (post && type!=18) return d*((dot(w0,x[0])+dot(w1,x[1]))+(dot(w2,x[2])+dot(w3,x[3])));
    if (post) return d*(dot(w0,x[0])+dot(w1,x[1])+dot(w2,x[2])+dot(w3,x[3]));
    return dot(d*w0,x[0])+dot(d*w1,x[1])+dot(d*w2,x[2])+dot(d*w3,x[3]);
}
