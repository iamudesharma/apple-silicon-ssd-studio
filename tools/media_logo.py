"""Offline comparison for a single transparent IN → OUT mark. No model is loaded.

Write the input once with --write-input DIR. Give the two backends only logo.png.
Run this tool on each output SVG or PNG to print metrics as JSON.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

import media_svg as svg


LOGO = """<svg xmlns="http://www.w3.org/2000/svg" width="512" height="256" viewBox="0 0 512 256">
<text id="in" x="70" y="153" text-anchor="middle" font-family="Helvetica" font-size="70" font-weight="bold" fill="#11374D">IN</text>
<path id="arrow" fill="#E95622" d="M133 105H248V62L319 128L248 194V151H133Z"/>
<text id="out" x="410" y="153" text-anchor="middle" font-family="Helvetica" font-size="70" font-weight="bold" fill="#11374D">OUT</text>
</svg>"""
REGIONS = {"IN": slice(0, 126), "arrow": slice(126, 326), "OUT": slice(326, 512)}


def fixture():
    png = svg.preview(LOGO)
    with Image.open(BytesIO(png)) as image:
        alpha = np.asarray(image.convert("RGBA"))[..., 3]
        if not all(alpha[:, region].any() for region in REGIONS.values()):
            raise RuntimeError("Incomplete fixture. Check the local Helvetica font.")
    return png


def _pixels(png):
    with Image.open(BytesIO(png), formats=["PNG"]) as image:
        if image.width * image.height > svg.MAX_PREVIEW or image.is_animated:
            raise ValueError("Expected a single bounded Studio preview")
        # Resample only for mask comparison. Report the native canvas separately.
        rgba = image.convert("RGBA").resize((512, 256), Image.Resampling.LANCZOS)
        data = np.asarray(rgba, dtype=np.float32)
        alpha = data[..., 3]
        white = 255 + (data[..., :3] - 255) * (alpha[..., None] / 255)
        return image.size, alpha, white


def _iou(a, b):
    return int((a & b).sum()) / max(1, int((a | b).sum()))


def _label(node):
    # Metadata such as <title> is never a visible label.
    return (node.text or "") + "".join(
        (_label(child) if child.tag == "tspan" else "") + (child.tail or "") for child in node
    )


def _objects(root, ink):
    """Hide each object and test which regions lose their visible ink.

    A label composed of multiple paths can be selected as a set or grouped,
    but cannot be renamed like an SVG text node. Retain this distinction.
    """
    nodes = [n for n in root.iter() if n.tag in svg.SHAPES or n.tag == "g"]
    stats = dict(paths=sum(n.tag == "path" for n in nodes), groups=sum(n.tag == "g" for n in nodes),
                 text_nodes=sum(n.tag == "text" for n in nodes))
    if (len(nodes) > 64 or len(svg._xml(root)) > 128_000 or
            int(root.get("width")) * int(root.get("height")) > 2_000_000):
        return dict(**stats, skipped="Too large for repeated object isolation renders")
    isolated = {name: np.zeros_like(ink[:, region]) for name, region in REGIONS.items()}
    singles = {name: [] for name in REGIONS}
    labels = []
    for index, node in enumerate(nodes):
        old = node.get("opacity")
        node.set("opacity", "0")
        try:
            _, _, hidden = _pixels(svg.preview(svg._xml(root)))
        finally:
            if old is None:
                del node.attrib["opacity"]
            else:
                node.set("opacity", old)
        changed = ink ^ (hidden.min(axis=2) < 180)
        total = int(changed.sum())
        if not total:
            continue
        for name, region in REGIONS.items():
            removed = changed[:, region] & ink[:, region]
            count = int(removed.sum())
            if count < .98 * total:
                continue
            isolated[name] |= removed
            if count >= .95 * ink[:, region].sum():
                singles[name].append(dict(index=index, tag=node.tag, id=node.get("id")))
                if name != "arrow" and node.tag == "text" and _label(node).strip() == name:
                    labels.append(name)
    coverage = {name: float(isolated[name].sum()) / max(1, int(ink[:, region].sum()))
                for name, region in REGIONS.items()}
    return dict(**stats, exact_editable_labels=sorted(set(labels)),
                independent_ink_coverage=coverage, single_object_choices=singles)


def measure(reference, path):
    if path.suffix.lower() == ".svg":
        if path.stat().st_size > svg.MAX_SOURCE:
            raise ValueError("SVG exceeds the Studio parser limit")
        root = svg._tree(path.read_text(encoding="utf-8"))
        png = svg.preview(svg._xml(root))
    elif path.suffix.lower() == ".png" and path.stat().st_size <= 80 * 1024**2:
        root, png = None, path.read_bytes()
    else:
        raise ValueError("Expected a Studio SVG or bounded PNG")
    _, ref_alpha, ref_rgb = _pixels(reference)
    (w, h), alpha, rgb = _pixels(png)
    expected = ref_rgb.min(axis=2) < 180
    ink = rgb.min(axis=2) < 180
    regions = {name: _iou(expected[:, region], ink[:, region]) for name, region in REGIONS.items()}
    arrow = REGIONS["arrow"]
    right = regions["arrow"]
    left = _iou(expected[:, arrow][:, ::-1], ink[:, arrow])
    direction = "uncertain"
    if max(right, left) >= .65 and abs(right - left) >= .12:
        direction = "right" if right > left else "left"
    return dict(source=str(path), width=w, height=h, aspect_ratio=w/h, aspect_preserved=w == 2*h,
                arrow_direction=direction, arrow_right_iou=right, arrow_left_iou=left,
                ink_iou=_iou(expected, ink), ink_iou_by_region=regions,
                alpha_iou=_iou(ref_alpha >= 128, alpha >= 128),
                transparent_background_fraction=float((alpha[ref_alpha == 0] < 128).mean()),
                rgb_mae_white=float(np.abs(rgb-ref_rgb).mean()),
                editability=_objects(root, ink) if root is not None else None,
                caveat="Template overlap uses fixed regions scaled to 512x256 on white. "
                       "Inspect outlined labels visually. Only separate visible SVG text counts "
                       "as exact editable labels. Isolation uses changes in the foreground mask.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-input", type=Path, metavar="DIR")
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if bool(args.write_input) == bool(args.output):
        parser.error("Pass either --write-input DIR or the SVG/PNG to measure")
    png = fixture()
    digest = hashlib.sha256(png).hexdigest()
    if args.write_input:
        folder = args.write_input
        folder.mkdir(parents=True, exist_ok=True)
        for name, content in (("logo.png", png), ("logo.svg", LOGO.encode())):
            with (folder / name).open("xb") as stream:
                stream.write(content)
        print(digest, folder / "logo.png")
    else:
        result = measure(png, args.output)
        print(json.dumps(dict(input_sha256=digest, **result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
