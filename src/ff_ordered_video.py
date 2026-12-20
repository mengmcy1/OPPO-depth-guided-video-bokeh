"""Lift a tracked subject and noisy *predicted* disparity to a small stack.

The far and subject endpoints set a relative depth gauge. Use the same
gauge for every frame. Stop adding a new background level when the mean
squared decrease would fall below (1/8 of the focus interval)^2.
"""

import cv2
import numpy as np


def background_centres(hist, far, subject, *, binary=False):
    hist = np.asarray(hist, dtype=np.float64)
    if hist.shape != (256,) or not np.isfinite(hist).all() or hist.min() < 0 or hist.sum() <= 0:
        raise ValueError("A nonempty disparity histogram is required")
    if not (0 <= far < subject <= 1):
        raise ValueError("Invalid focus bracket")
    levels = [float(far)]
    if binary:
        return levels
    fraction = hist / hist.sum()
    q = np.arange(256) / 255.0
    lo = subject - far
    cost = ((q[:, None] - q[None, :]) / lo) ** 2
    current = ((q - far) / lo) ** 2
    # Never infer a new layer *at* the tracked subject. There is no
    # depth evidence for a distinct ordering in its immediate vicinity.
    available = abs(q - subject) > 0.125 * lo
    for _ in range(3):
        improvement = np.maximum(current[:, None] - cost, 0)
        value = fraction @ improvement
        index = int(np.argmax(np.where(available, value, -1.0)))
        if value[index] < (1.0 / 8.0) ** 2:
            break
        levels.append(float(q[index]))
        current = np.minimum(current, cost[:, index])
        available &= abs(q - q[index]) > 0.125 * lo
    return levels


def stratify(profile, track, far, subject, *, binary=False):
    """Construct ordered, temporally locked surface identities without labels."""
    if (
        profile.ndim != 3
        or profile.shape != track.shape
        or profile.dtype != np.uint8
        or track.dtype != bool
    ):
        raise ValueError("Expected [T,H,W] byte disparity and binary tracks")
    if not (track.any((1, 2)).all() and (~track).any((1, 2)).all()):
        raise ValueError("Every frame should contain background and subject pixels")
    hist = np.zeros(256, np.int64)
    for q, m in zip(profile, track, strict=True):
        safe = cv2.dilate(m.astype("uint8"), np.ones((11, 11), "uint8")) == 0
        hist += np.bincount(q[safe], minlength=256)
    if not hist.any():
        hist = np.bincount(profile[~track], minlength=256)
    values = background_centres(hist, far, subject, binary=binary)
    spans = sorted([*values, float(subject)], reverse=True)
    depth = np.asarray(spans, dtype="f")
    tracked = spans.index(float(subject))
    distance = abs(depth[None, :] * 255 - np.arange(256)[:, None])
    distance[:, tracked] = np.inf
    lut = np.argmin(distance, axis=1).astype("uint8")
    index = np.stack([lut[cv2.medianBlur(q, 5)] for q in profile])
    index[track] = tracked
    return index, depth, tracked
