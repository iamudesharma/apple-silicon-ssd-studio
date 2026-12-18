"""Read GGUF v3 headers only. Tensor payloads can be larger than physical memory."""
import struct
import sys
from collections import Counter

formats = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}


def header(f):
    def read(n):
        b = f.read(n)
        if len(b) != n:
            raise EOFError('truncated GGUF header')
        return b

    def get(fmt):
        return struct.unpack('<'+fmt, read(struct.calcsize('<'+fmt)))[0]

    def value(t):
        if t == 8:
            return read(get('Q'))
        if t == 9:
            tt, count = get('I'), get('Q')
            if count > 1000:
                if tt == 8:
                    for _ in range(count):
                        f.seek(get('Q'), 1)
                else:
                    f.seek(count * struct.calcsize('<'+formats[tt]), 1)
                return tt, count
            return tt, [value(tt) for _ in range(count)]
        return get(formats[t])

    if read(8) != b'GGUF'+struct.pack('<I', 3):
        raise ValueError('expected GGUF v3')
    nt, nk = get('Q'), get('Q')
    props = {}
    for _ in range(nk):
        key = value(8).decode()
        t = get('I')
        start = f.tell()
        v = value(t)
        end = f.tell()
        f.seek(start)
        props[key] = (t, v, read(end-start))
    tensors = {}
    for _ in range(nt):
        name = value(8).decode()
        dims = [get('Q') for i in range(get('I'))]
        tensors[name] = (dims, get('I'), get('Q'))
    align = props.get('general.alignment', (4,32))[1]
    return props, tensors, (f.tell()+align-1)//align*align


if __name__ == '__main__':
    with open(sys.argv[1],'rb') as f:
        p,t,b = header(f)
    for k,(typ,v,_) in p.items():
        print(k, typ, str(v)[:190])
    print('data starts', b)
    for k,v in t.items():
        if not k.startswith('blk.') or k.split('.')[1] in {'0','1','3'}:
            print(k,v)
    print(Counter((name.split('.')[2],typ) for name,(_,typ,_) in t.items() if '_exps.' in name))
