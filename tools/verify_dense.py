"""Add two-token Metal matvec pipelines after prepare.py patches b13098.

Q4_VERIFY_MV=1 selects the normal narrow verification path. On top of it,
Q4_VERIFY_DENSE is an optional bit mask (Q5_K 1, Q4_K 2, Q6_K 4, Q8_0 8).
Bit 16 pairs only the Q4 mixer. Bits 32 and 64 tile four independent rows
of the Q5 output and Q4 QKV gate respectively, unless pairing is requested.
The default is zero. Each lane decodes the weight once and applies it to two
independent FP32 columns. Odd tails duplicate the final input and store once.
"""
from pathlib import Path
import re
import sys


SELECT = '''
    // The existing MV encoder already dispatches ceil(ne11/nr1) groups.
    // A separate entry point also separates the pipeline cache keys.
    if (ne11 >= 2 && ne11 <= 8 && ne12 == 1 && ne13 == 1 && ne02 == 1 && ne03 == 1 &&
            tsrc1 == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ne00 % 256 == 0 &&
            ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
            ggml_is_contiguous(op) && getenv("Q4_VERIFY_MV")) {
        const char * choice = getenv("Q4_VERIFY_DENSE");
        const int mask = choice ? atoi(choice) : 0;
        const int family = tsrc0 == GGML_TYPE_Q5_K ? 1 : tsrc0 == GGML_TYPE_Q4_K ? 2 :
                           tsrc0 == GGML_TYPE_Q6_K ? 4 : tsrc0 == GGML_TYPE_Q8_0 ? 8 : 0;
        const bool mixer = tsrc0 == GGML_TYPE_Q4_K && ne00 == 256 && ne01 == 8192;
        if (((mask & family) || ((mask & 16) && mixer)) && ne01 % (nr0*nsg) == 0) {
            suffix = "_q4v";
            nr1 = 2;
            if (mixer && getenv("Q4_QUADS")) {
                nr0 = 4*N_R0_Q4_K;
                nsg = 4;
            }
        } else if (ne00 == 2048 && ne01 % (4*nsg) == 0 &&
                   (((mask & 32) && family == 1 && ne01 == 248320) ||
                    ((mask & 64) && family == 2 && ne01 == 12288))) {
            nr0 = 4;
        }
    }
'''


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f'unexpected b13098 matvec source around {old!r}')
    return text.replace(old, new)


def k_pair(kernel, quant):
    """Lift the original K-quant formula, including its exact grouping, to float2."""
    name = f'kernel_mul_mv_{quant}_f32'
    _, impl = kernel.split('void ' + name + '_impl(')
    impl, wrapper = impl.split('[[host_name("' + name + '")]]', 1)
    header = wrapper.split(' {', 1)[0].replace(name, name + '_q4v')
    body = impl.split(' {', 1)[1].split('    device float * dst_f32 =', 1)[0]
    body = replace_once(body, 'const int r1 = tgpig.y;', '''const int r1 = 2*tgpig.y;
    const bool second = r1 + 1 < args.ne11;
    const int delta = second ? args.ne00 : 0;''')
    body = re.sub(r'float sumf\[nr0\]\s*=\s*\{[^}]*\};', 'float2 sumf[nr0] = {};', body)
    body = replace_once(body, 'float yl[16]', 'float2 yl[16]')
    body = body.replace('float yh[16]', 'float2 yh[16]')
    body = re.sub(r'float4 (sumy|acc1|acc2|sums) = \{[^}]*\};', r'float2 \1[4] = {};', body)
    # Keep each originally scalar weight mask, scale, and high-bit test.
    # Only the activation loads and the accumulators have two components.
    body, loads = re.subn(r'(y[lh]\[[^\]]+\] = )(y[124]?)\[([^\]]+)\];',
                          r'\1float2(\2[\3], \2[delta + \3]);', body)
    if loads != 4 or 'float2 sumf[nr0]' not in body:
        raise RuntimeError('unexpected activation reads in ' + name)
    body = re.sub(r'(\? y[lh]\[[^\]]+\] :) 0.f;', r'\1 float2(0.f);', body)
    # The scalar expressions promote the quantized scales to float. Metal
    # requires explicit promotion when multiplying a float vector by a half.
    body = re.sub(r'\b(dh|sc8)\[([0-9])\]', r'float(\1[\2])', body)
    if quant in ('q4_K', 'q5_K'):
        body = re.sub(r'\* (\(q[12]\[[il]\] & 0x[0-9A-F]+\))', r'* float\1', body)
    else:
        body = re.sub(r'\bsc\[([0-9])\]', r'float(sc[\1])', body)
        body = body.replace('* ((int8_t)', '* float((int8_t)')
    # A 256-element mixer block has just eight active lanes. As in the
    # single-token specialization, replay each octet in lanes 0..7.
    quad = ''
    if quant == 'q4_K':
        header += ' {\n    const bool quads = FC_q4_rows == 4*N_R0_Q4_K;'
        quad = '''
    if (quads) {
        const int base = (r0*NSG + sgitg)*nr0*4;
        for (ushort part=0; part<4; ++part) {
            for (ushort row=0; row<nr0; ++row) {
                const ushort src = 8*part+(tiisg&7);
                float x = simd_shuffle(sumf[row].x, src);
                float y = simd_shuffle(sumf[row].y, src);
                x = simd_sum(tiisg < 8 ? x : 0.f);
                y = simd_sum(tiisg < 8 ? y : 0.f);
                if (!tiisg) {
                    out[base+part*nr0+row] = x;
                    if (second) out[args.ne0+base+part*nr0+row] = y;
                }
            }
        }
        return;
    }
'''
    else:
        header += ' {'
    return header + f'\n    constexpr int nr0 = N_R0_{quant.upper()};' + body + '''
    device float * out = (device float *)dst + r1*args.ne0;
''' + quad + '''
    for (int row=0; row<nr0; ++row) {
        const float xsum = simd_sum(sumf[row].x);
        const float ysum = simd_sum(sumf[row].y);
        if (!tiisg) {
            out[first_row+row] = xsum;
            if (second) out[args.ne0+first_row+row] = ysum;
        }
    }
}
'''


def patched(device, kernel):
    marker = '// Q4 paired verification matvec'
    if marker in device:
        device = device.split(marker, 1)[0] + device.split(marker + ' end\n', 1)[1]
    kernel = kernel.split(marker, 1)[0]
    anchor = '    snprintf(base, 256, "kernel_mul_mv_%s_%s%s",'
    device = replace_once(device, anchor, marker + SELECT + marker + ' end\n' + anchor)
    if 'FC_q4_rows' not in kernel or 'Q4_TILE' not in device:
        raise RuntimeError('run tools/prepare.py before the paired verification pass')
    shader = ''.join(k_pair(kernel, quant) for quant in ('q5_K', 'q4_K', 'q6_K'))
    shader += (Path(__file__).resolve().parents[1]/'kernels/verify_q8.metal').read_text()
    return device, kernel + marker + '\n' + shader + '\n'


def apply(lib: Path):
    metal = lib/'ggml/src/ggml-metal'
    files = [metal/'ggml-metal-device.cpp', metal/'kernels/mul_mv.metal']
    before = [path.read_text() for path in files]
    for path, old, new in zip(files, before, patched(*before)):
        if old != new:
            path.write_text(new)


if __name__ == '__main__':
    apply(Path(sys.argv[1]))
