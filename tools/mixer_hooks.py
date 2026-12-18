"""Specialize the 256x8192 mixer without forking GGML's packed arithmetic."""
def mixer(root,source,patch):
    file='ggml/src/ggml-metal/kernels/mul_mv.metal'
    data=source(file)
    a=data.index('template<int nr0, typename args_t>\nvoid kernel_mul_mv_q4_K_f32_impl(')
    b=data.index('template<int nr0, typename args_t>\nvoid kernel_mul_mv_q5_K_f32_impl(',a)
    original=data[a:b]
    new=original
    call='kernel_mul_mv_q4_K_f32_impl<N_R0_Q4_K, constant ggml_metal_kargs_mul_mv &>'
    for old,replace in [
        ('template<int nr0, typename args_t>', 'template<int nr0, typename args_t, bool quads=false>'),
        ('const short ix = tiisg/8;', 'const short ix = quads ? 0 : tiisg/8;'),
        ('const int first_row = (r0 * NSG + sgitg) * nr0;',
         'const int first_row = ((r0 * NSG + sgitg) * (quads?4:1) + (quads?tiisg/8:0))*nr0;'),
        ('    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {',
         (root/'kernels/mixer.metal').read_text()+'    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {'),
        (call,'''if (FC_q4_rows == 4*N_R0_Q4_K && args.ne00 == 256) {
        kernel_mul_mv_q4_K_f32_impl<N_R0_Q4_K, constant ggml_metal_kargs_mul_mv &, true>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
        return;
    }
    '''+call)
    ]:
        if new.count(old)!=1:
            raise ValueError('unexpected Q4_K implementation')
        new=new.replace(old,replace)
    marker='constant short FC_mul_mv_nsg'
    variant=[(original,new),(marker,'constant short FC_q4_rows [[function_constant(FC_MUL_MV + 6)]];\n'+marker)]
    signature='[[host_name("kernel_mul_mv_q8_0_f32")]]'
    variant.append((signature,(root/'kernels/q8_mv.metal').read_text()+'\n'+signature))
    call='    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ggml_metal_kargs_mul_mv &>'
    variant.append((call,'''    if (FC_q4_rows==1) {
        q4_q8_mv<1>(args,src0,src1,dst,shmem,tgpig.x,tiisg,sgitg);
        return;
    }
    if (FC_q4_rows==4) {
        q4_q8_mv<4>(args,src0,src1,dst,shmem,tgpig.x,tiisg,sgitg);
        return;
    }
'''+call))
    for bits in (4,5,6):
        call=f'kernel_mul_mv_q{bits}_K_f32_impl<N_R0_Q{bits}_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);'
        choices=''
        for tile in ((2,4) if bits==5 else (1,4)):
            choices+=f'''if (FC_q4_rows=={tile}) {{
        {call.replace(f'N_R0_Q{bits}_K',str(tile))}
        return;
    }}
    '''
        variant.append((call,choices+call))
    patch(file,variant)
