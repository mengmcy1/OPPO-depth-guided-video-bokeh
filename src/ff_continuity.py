"""Offline continuation of observed near occluders.

A component may enter through the frozen distance and motion tests only.
A second, weak detection can continue a confirmed component if it is at
the same material position. This stage never copies its colors or depth.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Correspondence:
    # Current grid -> previous grid. Index maps use native raster coordinates.
    index: np.ndarray
    valid: np.ndarray


def adjacent(a, b):
    """Bidirectional checks for the two possible directions in an offline clip."""
    if a.shape != b.shape or a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError("Paired RGB8 frames required")
    h, w = a.shape[:2]

    def gray(x):
        return cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (w // 2, h // 2), interpolation=cv2.INTER_AREA)

    l, r = gray(a), gray(b)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def flow(u, v):
        q = dis.calc(u, v, None)
        return cv2.resize(q, (w, h)) * np.array([w / u.shape[1], h / u.shape[0]], dtype="f")

    f = flow(l, r)
    g = flow(r, l)
    y, x = np.ogrid[:h, :w]

    def check(current, previous, u, d):
        pos = u.copy()
        pos[..., 0] += x
        pos[..., 1] += y
        residual = u + cv2.remap(d, pos, None, cv2.INTER_LINEAR)
        good = np.max(abs(residual), axis=2) < 1.5
        err = cv2.absdiff(current, cv2.remap(previous, pos, None, cv2.INTER_LINEAR))
        good &= err.max(axis=2) < 45
        i, j = np.rint(pos).astype("i").transpose(2, 0, 1)
        good &= (i >= 0) & (i < w) & (j >= 0) & (j < h)
        return Correspondence((j * w + i).clip(0, h * w - 1), good)

    return check(b, a, g, f), check(a, b, f, g)


@dataclass
class Trace:
    # Consecutive confirmations, and age since last independently accepted support.
    eligible: np.ndarray
    age: np.ndarray


def update(base, wide, link=None, previous=None, *, ttl=12, minimum=64):
    """Confirm on two observations. All missing, conflicted or expired pieces exit.

    At splits, evaluate each daughter on its own current pixels. History only
    inherits a role at a currently measured, motion-verified detection.
    """
    if base.shape != wide.shape or base.ndim != 2 or base.dtype != bool or wide.dtype != bool:
        raise ValueError("Two binary maps of identical size required")
    if not 1 <= ttl < 254:
        raise ValueError("Invalid lifetime")
    seen = base | wide
    age = np.full(base.shape, 255, dtype=np.uint8)
    age[base] = 0
    accepted = base.copy()
    if previous is None or link is None or not seen.any() or previous.age.min() == 255:
        return accepted, Trace(np.zeros_like(base), age)
    if link.index.shape != seen.shape or previous.age.shape != seen.shape:
        raise ValueError("Resolution changed")
    # A first observation has age zero but cannot yet promote unseen candidates.
    source = previous.age.reshape(-1)[link.index]
    eligible = previous.eligible.reshape(-1)[link.index]
    direct = (source == 0) & link.valid
    trusted = (source < ttl) & eligible & link.valid
    labels = cv2.connectedComponents(cv2.dilate(seen.astype("uint8"), np.ones((3, 3), "uint8")))[1]

    def count(m):
        return np.bincount(labels[m], minlength=labels.max() + 1)

    size = count(seen)
    overlap = count(seen & trusted)
    verified = count(base & direct)
    signal = count(base)
    pass_link = overlap >= np.maximum(minimum, 0.45 * size)
    promote = (verified >= np.maximum(minimum, 0.45 * size)) & (signal >= 0.6 * size)
    propagate = (pass_link | promote)[labels] & seen
    # Direct confirmations can seed a component but cannot bless an unrelated
    # weak strip that merely appeared at the same time.
    accepted |= wide & propagate & pass_link[labels]
    for key in np.flatnonzero(pass_link):
        sel = (labels == key) & seen
        last = source[sel & trusted]
        age[sel & ~base] = min(ttl, 1 + int(np.median(last)))
    return accepted, Trace(accepted & propagate, age)


def crossing(base, subject, *, minimum=64):
    """Only seed extensions from a measured gap between two subject pieces.

    A nearby parallel edge alone does not establish which surface is in front.
    Both horizontal and vertical scans exclude the subject itself.
    """
    if base.shape != subject.shape or base.ndim != 2 or base.dtype != bool:
        raise ValueError("Aligned support and subject required")
    if not base.any() or not subject.any():
        return np.zeros_like(base)
    radius = max(4, round(min(base.shape) * 40 / 576))
    fg = cv2.erode(subject.astype("uint8"), np.ones((5, 5), "uint8"))

    def gap(mask):
        line = np.ones((1, radius + 1), "uint8")
        lo = cv2.dilate(mask, line, anchor=(0, 0))
        hi = cv2.dilate(mask, line, anchor=(radius, 0))
        return (lo & hi).astype(bool)

    valid = base & ~subject.astype(bool) & (gap(fg) | gap(fg.T).T)
    if valid.sum() < minimum:
        return np.zeros_like(base)
    n, labels = cv2.connectedComponents(cv2.dilate(base.astype("uint8"), np.ones((3, 3), "uint8")))
    count = np.bincount(labels[valid], minlength=n)
    return base & (count[labels] >= minimum)


def associate(rgb, strict, loose, *, ttl=12, twoway=True, subject=None):
    """Return causal and (optional) bidirectional selections for one clip."""
    if not len(strict) or rgb.shape[:3] != strict.shape or loose.shape != strict.shape:
        raise ValueError("Clip and masks must be aligned")
    if not (loose & ~strict).any() or not strict.any():
        return strict.copy(), strict.copy()
    seed = strict
    if subject is not None:
        if subject.shape != strict.shape:
            raise ValueError("Mismatched subject")
        seed = np.stack([crossing(x, y) for x, y in zip(strict, subject, strict=True)])
        if not seed.any():
            return strict.copy(), strict.copy()

    def direction(step):
        out = strict.copy()
        old = None
        for j in range(len(rgb)) if step == 1 else reversed(range(len(rgb))):
            corr = None
            if old is not None and old.age.min() < 255 and (strict[j].any() or loose[j].any()):
                corr = adjacent(rgb[j - step], rgb[j])[0]
            if subject is None:
                out[j], old = update(strict[j], loose[j], corr, old, ttl=ttl)
            else:
                current, old = update(seed[j], loose[j] | strict[j], corr, old, ttl=ttl)
                # A freshly detected piece of the same confirmed trace can
                # reset age even after it has left the foreground subject.
                old.age[old.eligible & strict[j]] = 0
                out[j] |= current
        return out

    causal = direction(1)
    return causal, (causal | direction(-1) if twoway else causal.copy())
