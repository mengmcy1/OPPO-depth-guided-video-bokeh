"""An output-aware schedule for the frozen Video Depth Anything offline model.

Only skip windows with no nonzero output weight. Keep 32 frames for
every attention pass, including the original replicated end padding.
Reuse already transformed keyframes and align via the upstream utilities.
"""

import numpy as np
import torch
from torch.nn import functional as F

WINDOW = 32
STRIDE = 22
KEYS = (0, 12, 24, 25, 26, 27, 28, 29, 30, 31)
CROSSFADE = 8


def starts(n):
    if n <= 0:
        raise ValueError("Empty sequence")
    # First two inputs of each subsequent window are alignment anchors.
    # Position 2 has exactly zero fade-in weight. The earliest nonzero
    # contribution is at absolute index start + 3.
    return (0, *range(STRIDE, n - 3, STRIDE))


def indices(n):
    before = ()
    for start in starts(n):
        head = tuple(before[j] for j in KEYS) if start else ()
        seq = head + tuple(min(n - 1, start + j) for j in range(len(head), WINDOW))
        yield start, seq
        before = seq


def _transform(source, frames, size):
    import cv2

    h, w = frames.shape[1:3]
    ratio = max(h, w) / min(h, w)
    if ratio > 1.78:
        size = 14 * round(int(size * 1.777 / ratio) / 14)
    if size < 14:
        raise ValueError("Frame aspect ratio too large for VDA")
    scale = source.Resize(
        width=size,
        height=size,
        keep_aspect_ratio=True,
        resize_target=False,
        ensure_multiple_of=14,
        resize_method="lower_bound",
        image_interpolation_method=cv2.INTER_CUBIC,
    )
    norm = source.NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    prepare = source.PrepareForNet()

    def encode(frame):
        values = scale({"image": frame.astype(np.float32) / 255.0})
        return torch.from_numpy(prepare(norm(values))["image"])

    return encode


def align(planes, source, n):
    """Only the initial anchor and the final eight raw outputs need to survive."""
    position = None
    result = None
    expected = iter(starts(n))
    for start, d in planes:
        if start != next(expected, None) or d.shape[0] != WINDOW:
            raise ValueError("Incomplete or out-of-order VDA predictions")
        if not start:
            result = np.empty((n, *d.shape[1:]), dtype=d.dtype)
            result[: min(n, WINDOW)] = d[: min(n, WINDOW)]
            first = d[0].copy()
            merged = d
        else:
            previous, tail = position
            a = d[:2].reshape(-1, d.shape[-1])
            target = np.concatenate([first, previous], axis=0)
            gain, bias = source.compute_scale_and_shift(a, target, np.ones_like(target, dtype=bool))
            merged = d * gain + bias
            merged[merged < 0] = 0
            fade = source.get_interpolate_frames(list(tail), list(merged[2:10]))
            length = min(CROSSFADE, n - start - 2)
            result[start + 2 : start + 2 + length] = fade[:length]
            rest = min(STRIDE, max(0, n - start - 10))
            if rest:
                result[start + 10 : start + 10 + rest] = merged[10 : 10 + rest]
        position = (merged[KEYS[1]].copy(), merged[-CROSSFADE:].copy())
        del merged, d
    if result is None or next(expected, None) is not None:
        raise ValueError("Missing VDA output")
    return result


@torch.inference_mode()
def video_depth(net, frames, *, input_size=518, device="cuda", fp32=False):
    # Only import this in the VDA worker, after verifying the frozen revision.
    from video_depth_anything import video_depth as source

    if net.training or net.metric:
        raise ValueError("Expected the frozen relative-depth model in evaluation mode")
    cfg = (source.INFER_LEN, source.OVERLAP, source.INTERP_LEN, tuple(source.KEYFRAMES))
    if cfg != (WINDOW, 10, CROSSFADE, KEYS):
        raise RuntimeError("The frozen video model changed the temporal sampling contract")
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError("Expected a video of RGB bytes")
    n, h, w, _ = frames.shape
    transform = _transform(source, frames, input_size)

    def planes():
        features = {}
        for start, order in indices(n):
            features = {i: features[i] for i in set(order).intersection(features)}
            for i in order:
                if i not in features:
                    features[i] = transform(frames[i])
            batch = torch.stack([features[i] for i in order]).unsqueeze(0).to(device)
            with torch.autocast(device_type=device, enabled=not fp32):
                value = net(batch)
            maps = F.interpolate(
                value[0].unsqueeze(1).to(batch.dtype), size=(h, w), mode="bilinear", align_corners=True
            )
            array = maps[:, 0].cpu().numpy()
            del batch, value, maps
            yield start, array
            del array

    return align(planes(), source, n)
