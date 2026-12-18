"""Compare rendered geometry or inspect a bounded frame sequence. No inference."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image


def measure_svg(source,output):
    rgba=[]
    for path in (source,output):
        with Image.open(path) as im:
            rgba.append(np.array(im.convert('RGBA'),dtype=np.float32))
    a,b=rgba
    if a.shape!=b.shape:
        raise ValueError('Compare identical preview dimensions')
    alpha=a[...,3]>=128
    beta=b[...,3]>=128
    union=(alpha|beta)
    def white(im):
        return 255 + (im[...,:3]-255)*(im[...,3:4]/255)
    mae=np.abs(white(a)-white(b))
    data=output.with_suffix('.svg').read_bytes()
    root=ET.fromstring(data)
    tags=[e.tag.split('}')[-1] for e in root.iter()]
    paths=[e.get('d','') for e in root.iter() if e.tag.endswith('}path')]
    return dict(reference=str(source),output=str(output),sha256=hashlib.sha256(data).hexdigest(),
                mask_iou=float((alpha&beta).sum()/union.sum()) if union.any() else None,
                rgb_mae_white=float(mae.mean()),foreground_rgb_mae_white=float(mae[union].mean()) if union.any() else None,
                width=a.shape[1],height=a.shape[0],svg_bytes=len(data),groups=tags.count('g'),
                paths=len(paths),path_characters=sum(map(len,paths)),embedded_images=tags.count('image'))


def measure_video(archive,extract):
    digest=hashlib.sha256()
    deltas=[]
    last=None
    if extract:
        extract.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as frames:
        files=sorted(frames.namelist())
        for i,name in enumerate(files):
            with frames.open(name) as f, Image.open(f) as image:
                rgb=np.array(image.convert('RGB'))
            digest.update(rgb.tobytes())
            if last is not None:
                deltas.append(float(np.abs(rgb.astype(np.int16)-last).mean()))
            last=rgb
            if extract and i in (0,len(files)//2,len(files)-1):
                # Export existing frame bytes verbatim.
                (extract/f'frame-{i:04d}.png').write_bytes(frames.read(name))
        return dict(source=str(archive),frames=len(files),height=last.shape[0],width=last.shape[1],
                    rgb_sha256=digest.hexdigest(),consecutive_rgb_mae=deltas,
                    mean_consecutive_rgb_mae=float(np.mean(deltas)) if deltas else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--extract',type=Path,help='export first, middle and final archived PNGs')
    args=parser.parse_args()
    if args.source:
        result=measure_svg(args.source,args.output)
    else:
        result=measure_video(args.output,args.extract)
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
