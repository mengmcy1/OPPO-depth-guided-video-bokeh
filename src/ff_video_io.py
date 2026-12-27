"""Ordered video frames, Query control-grid conversion and encoded outputs."""

import json

import cv2
import numpy as np


def image_paths(path):
    return [p for p in sorted(path.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]


def frames(path):
    if path.is_dir():
        for p in image_paths(path):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Cannot read {p.name}")
            yield img, 24.0
    else:
        stream = cv2.VideoCapture(str(path))
        try:
            fps = stream.get(cv2.CAP_PROP_FPS)
            if not stream.isOpened():
                raise ValueError(f"Cannot read {path}")
            while True:
                ok, img = stream.read()
                if not ok:
                    break
                yield img, fps if np.isfinite(fps) and fps > 0 else 24.0
        finally:
            stream.release()


def read_clip(source, limit, upright=False):
    """Frames on a canvas of 1280 x 720, the frame rate, the original shape, and the part of the canvas they fill.

    With upright, a video taller than wide gets a canvas of 720 x 1280, the same camera held upright.
    Otherwise it stands in the middle of the wide one, at 400 x 720 for 9:16.
    """
    batch = []
    shape = None
    for im, rate in frames(source):
        if shape is None:
            shape = im.shape
            fps = rate
        if im.shape != shape:
            raise ValueError("The video changed resolution")
        h, w = im.shape[:2]
        width, height = (720, 1280) if upright and h > w else (1280, 720)
        scale = min(width / w, height / h)
        a, b = round(w * scale / 10) * 10, round(h * scale / 10) * 10
        if not a or not b:
            raise ValueError("Invalid aspect ratio")
        l, t = (width - a) // 2, (height - b) // 2
        small = cv2.resize(im, (a, b), interpolation=cv2.INTER_AREA if scale <= 1 else cv2.INTER_LINEAR)
        sample = cv2.copyMakeBorder(small, t, height - b - t, l, width - a - l, cv2.BORDER_REPLICATE)
        batch.append(cv2.cvtColor(sample, cv2.COLOR_BGR2RGB))
        if limit and len(batch) >= limit:
            break
    if len(batch) < 5:
        raise ValueError("At least five video frames are needed")
    return np.stack(batch), fps, shape, (l, t, a, b)


def read_controls(path, shape):
    """Load the prepared disparity and mask pair on the input RGB grid."""
    with np.load(path, allow_pickle=False) as z:
        q, masks = z["q"], z["masks"]
    if q.shape != shape:
        raise ValueError("Controls must match the length and 720p grid")
    return q, masks


def writer(path, fps):
    import imageio.v2 as imageio

    return imageio.get_writer(
        str(path), fps=fps, codec="libx264", quality=9, macro_block_size=None, output_params=["-threads", "3"]
    )


def write_frame(dest, index, i, frame, roi, video):
    """Crop on the output grid and publish the same RGB bytes to PNG and MP4."""
    x, y, w, h = roi
    shot = np.ascontiguousarray(frame[y : y + h, x : x + w])
    if not cv2.imwrite(
        str(dest / f"take-{index:02}/{i:05}.png"),
        shot[:, :, ::-1],
        [cv2.IMWRITE_PNG_COMPRESSION, 1],
    ):
        raise OSError(dest)
    video.append_data(shot)


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, allow_nan=False)
        f.write("\n")
