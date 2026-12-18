"""Share one packed weight decode between two independent token projections."""


def group_kernels(root):
    source = (root/'kernels/iq.metal').read_text()
    start = 'inline float q4_packed_dot(device const uchar * row,uint i,ushort type,float4x4 x,bool post) {'
    split = '    // Match the previous Metal path'
    if source.count(start) != 1 or source.count(split) != 1:
        raise RuntimeError('unexpected packed IQ implementation')
    decode, dot = source.split(start)[1].split(split)
    if not dot.rstrip().endswith('}') or dot.count('return ') != 3:
        raise RuntimeError('unexpected packed IQ arithmetic')
    # Generate the two-token form from the same unpack and reduction expressions.
    return '''
inline float q4_group_dot(float4 w0, float4 w1, float4 w2, float4 w3,
                          float d, ushort type, float4x4 x, bool post) {
''' + split + dot + '''
inline float2 q4_group_pair(device const uchar * row, uint i, ushort type,
                            float4x4 x, float4x4 y) {
''' + decode + '''
    return float2(q4_group_dot(w0,w1,w2,w3,d,type,x,q4_vector_iq),
                  q4_group_dot(w0,w1,w2,w3,d,type,y,q4_vector_iq));
}
''' + (root/'kernels/group.metal').read_text()
