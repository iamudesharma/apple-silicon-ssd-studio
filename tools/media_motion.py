"""Measure motion in an orange-sailboat frames.zip or local MP4 without inference.

Check the crops visually. All high-chroma orange pixels inside --boat contribute
to the centroid. Use textured stationary scenery for --background. Background
translation is integer phase correlation against frame zero, with a range of
less than half the crop in each axis. These measures cannot identify objects,
prove subpixel motion or distinguish coherent light changes from real motion.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image


def frames(path):
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".png")]
        for name in sorted(names, key=lambda n: int(Path(n).stem)):
            with archive.open(name) as stream, Image.open(stream, formats=["PNG"]) as im:
                yield np.asarray(im.convert("RGB"))


def inspect_video(path, boat=None, background=None):
    """Inspect the encoded delivery too. Decode sequentially, without resizing or resampling."""
    if path.suffix.lower() != ".mp4":
        return measure(frames(path), boat, background)
    import imageio_ffmpeg
    with closing(imageio_ffmpeg.read_frames(str(path.resolve()), pix_fmt="rgb24",
                                           input_params=["-protocol_whitelist", "file"],
                                           output_params=["-fps_mode", "passthrough"])) as reader:
        meta = next(reader)
        w, h = meta["size"]
        arrays = (np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3) for buf in reader)
        return dict(fps=meta["fps"], codec=meta["codec"], **measure(arrays, boat, background))


def crop(frame, box):
    x, y, w, h = box
    if min(x, y) < 0 or min(w, h) < 1 or x + w > frame.shape[1] or y + h > frame.shape[0]:
        raise ValueError("Crop must be within each frame")
    return frame[y:y+h, x:x+w]


def sail(frame, box):
    r, g, b = np.moveaxis(crop(frame, box), 2, 0)
    y, x = np.nonzero((r > 160) & (r - b > 140) & (r - g > 10) & (g > b))
    if x.size < 16:
        return None, x.size
    return (float(x.mean()) + box[0], float(y.mean()) + box[1]), x.size


def translation(first, current):
    """Integer dx, dy from frame zero and Pearson agreement after alignment."""
    a, b = first - first.mean(), current - current.mean()
    if min(a.std(), b.std()) < 1:
        return None, None
    cross = np.fft.rfft2(b) * np.fft.rfft2(a).conj()
    score = np.fft.irfft2(cross / np.maximum(abs(cross), 1e-6), s=a.shape, axes=(0, 1))
    peak = np.unravel_index(score.argmax(), a.shape)
    dy, dx = [int((i + n//2) % n - n//2) for i, n in zip(peak, a.shape)]
    # Compare overlapping pixels only, without wrapping edges.
    height, width = a.shape
    y, x = max(0, -dy), max(0, -dx)
    h, w = height - abs(dy), width - abs(dx)
    p = a[y:y+h, x:x+w]
    q = b[y+dy:y+dy+h, x+dx:x+dx+w]
    p, q = p - p.mean(), q - q.mean()
    norm = np.sqrt((p*p).sum() * (q*q).sum())
    return (dx, dy), float((p*q).sum() / norm) if norm else None


def trajectory(track):
    if any(point is None for point in track):
        return None
    points = np.asarray(track)
    delta = points[-1] - points[0]
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    distance = float(np.linalg.norm(delta))
    return dict(start_xy_px=points[0].tolist(), end_xy_px=points[-1].tolist(),
                net_xy_px=delta.tolist(), distance_px=distance,
                rightward_intervals=int((np.diff(points[:, 0]) > 0).sum()),
                max_excursion_px=float(np.linalg.norm(points - points[0], axis=1).max()),
                path_px=length, directness=distance / length if length else None)


def measure(sequence, boat=None, background=None):
    """Stream frames and retain only first, previous and last change fields."""
    first = last = prev_delta = None
    track, camera, area, agreement, cosines = [], [], [], [], []
    change = 0.0
    for pixels in sequence:
        rgb = np.asarray(pixels, dtype=np.float32)
        if first is None:
            height, width, channels = rgb.shape
            if channels != 3:
                raise ValueError("Expected RGB frames")
            boat = boat or (0, 0, width, height)
            background = background or (0, 0, width, max(1, height // 6))
            first = rgb
            reference = crop(first, background).mean(axis=2)
        if rgb.shape != first.shape:
            raise ValueError("Frame sizes differ")
        point, count = sail(rgb, boat)
        track.append(point)
        area.append(count)
        shift, corr = translation(reference, crop(rgb, background).mean(axis=2))
        camera.append(shift)
        agreement.append(corr)
        if last is not None:
            delta = rgb - last
            change += float(abs(delta).mean())
            energy = float((delta * delta).sum())
            if prev_delta is not None and energy and prev_energy:
                cosines.append(float((delta * prev_delta).sum()) / (energy * prev_energy)**0.5)
            prev_delta, prev_energy = delta, energy
        last = rgb

    if len(track) < 2:
        raise ValueError("Expected at least two frames")
    warnings = []
    if min(area) < 16:
        warnings.append("Orange sail missing or too small in some frames")
    elif max(area) > 1.5 * min(area):
        warnings.append("Orange area varies substantially. Check shape changes and other orange objects")
    relative = None
    if any(c is None or c < 0.8 for c in agreement):
        warnings.append("Weak background match. Select a stationary textured crop")
    elif min(area) >= 16:
        relative = trajectory(np.asarray(track) - np.asarray(camera))
        if relative["max_excursion_px"] < 1:
            warnings.append("No pixel-scale travel resolved. Centroid jitter may reflect changing colors")
    return dict(frames=len(track), width=width, height=height, boat_roi=boat, background_roi=background,
                orange_pixels_min_max=[min(area), max(area)], orange_centroid=trajectory(track),
                background=trajectory(camera), min_background_correlation=min(agreement) if None not in agreement else None,
                relative_centroid=relative, mean_consecutive_rgb_mae=change / (len(track) - 1),
                # Ratio 1 for monotone pixel changes, 0 for a return to the first frame.
                rgb_net_over_path=float(abs(last - first).mean()) / change if change else None,
                # +1 identical changes, -1 reversal. Static intervals are undefined.
                mean_change_cosine=float(np.mean(cosines)) if cosines else None,
                change_pairs=len(cosines), warnings=warnings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    for region in ("boat", "background"):
        parser.add_argument("--" + region, type=int, nargs=4, metavar=("LEFT", "TOP", "WIDTH", "HEIGHT"))
    args = parser.parse_args()
    metrics = inspect_video(args.archive, args.boat, args.background)
    print(json.dumps(dict(source=str(args.archive), **metrics), indent=2, allow_nan=False))
