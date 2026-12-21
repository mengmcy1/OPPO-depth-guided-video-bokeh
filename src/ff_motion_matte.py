"""Align independent, accepted near mattes before optical reconstruction.

No input luminance is used as a replacement colour. Propagate only matte
confidence at reciprocal, photometrically compatible positions.
"""

import cv2
import numpy as np


def fuse_alpha(current, aligned, valid):
    """Keep a soft central observation, correct large disagreements by a temporal median.

    Only change pixels with two independently accepted correspondences. An
    even-sized vote takes the midpoint. An isolated outlier can disappear
    completely, while a matte with no observations stays unchanged.
    """
    if aligned.shape != valid.shape or aligned.shape[1:] != current.shape or valid.dtype != bool:
        raise ValueError("Expected aligned alpha observations and a validity mask")
    if aligned.dtype != np.uint8 or current.dtype != np.uint8:
        raise ValueError("Matte observations must be uint8")
    if len(aligned) < 2:
        return current.copy()
    support = valid.sum(axis=0, dtype=np.int32)
    # Invalid observations sort to the right, even if a valid pixel is 255.
    stack = np.concatenate([current[None], np.where(valid, aligned, np.uint8(255))], axis=0)
    stack.sort(axis=0)
    a = np.take_along_axis(stack, (support // 2)[None], 0)[0].astype("f")
    b = np.take_along_axis(stack, ((support + 1) // 2)[None], 0)[0]
    median = (a + b) * 0.5
    delta = median - current
    amount = np.clip(2.0 * (np.abs(delta) / 255.0 - 0.25), 0.0, 1.0)
    amount = amount * amount * (3.0 - 2.0 * amount)
    return np.where(support >= 2, np.rint(current + amount * delta), current).astype("uint8")


def stabilize(rgb, mattes, *, offsets=(1, 4, 8)):
    """Yield per-frame mattes for one or more priors without redoing alignment.

    RGB is [T,H,W,3]. Mattes are [P,T,H,W], in sensor coordinates. Do not
    use previously fused alpha values as observations for another frame.
    """
    if rgb.dtype != np.uint8 or rgb.shape[-1] != 3 or mattes.shape[1:] != rgb.shape[:3]:
        raise ValueError("Different grids for RGB and alpha")
    if len(set(offsets)) != len(offsets) or min(offsets) < 1:
        raise ValueError("Different, positive temporal intervals are required")
    n, h, w = rgb.shape[:3]
    yy, xx = np.mgrid[:h, :w].astype("f")
    xy = np.stack([xx, yy], axis=2)
    gray = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in rgb]
    pending = [[] for _ in range(n)]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def observe(i, k, forward, backward):
        uv = xy + forward
        back = cv2.remap(backward, uv, None, cv2.INTER_LINEAR)
        valid = ((uv >= 0) & (uv < np.array([w - 1, h - 1], "f"))).all(-1)
        valid &= ((back + forward) ** 2).sum(-1) < 1.5**2
        sample = cv2.remap(rgb[k], uv, None, cv2.INTER_LINEAR)
        valid &= cv2.absdiff(rgb[i], sample).sum(-1) <= 3 * 24
        alpha = np.stack([cv2.remap(x, uv, None, cv2.INTER_LINEAR) for x in mattes[:, k]])
        pending[i].append((alpha, valid))

    for i in range(n):
        for dt in offsets:
            k = i + dt
            if k >= n:
                continue
            forward = dis.calc(gray[i], gray[k], None)
            reverse = dis.calc(gray[k], gray[i], None)
            observe(i, k, forward, reverse)
            observe(k, i, reverse, forward)
        if len(pending[i]) >= 2:
            maps, valid = map(np.stack, zip(*pending[i], strict=True))
            yield np.stack([fuse_alpha(x, maps[:, p], valid) for p, x in enumerate(mattes[:, i])])
        else:
            yield mattes[:, i].copy()
        pending[i].clear()
