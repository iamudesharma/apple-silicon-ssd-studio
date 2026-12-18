    // A 256-column Q4_K row occupies one superblock. Eight SIMD lanes
    // perform its arithmetic. Fill the remaining lanes with three other
    // row pairs and preserve the low-eight-lane simd_sum reduction tree.
    if (quads) {
        const int base = (r0*NSG + sgitg)*nr0*4;
        for (ushort part=0; part<4; ++part) {
            for (ushort row=0; row<nr0; ++row) {
                const float v=simd_shuffle(sumf[row],ushort(8*part+(tiisg&7)));
                const float total=simd_sum(tiisg<8 ? v : 0.f);
                if (tiisg==0) dst_f32[base+part*nr0+row]=total;
            }
        }
        return;
    }
