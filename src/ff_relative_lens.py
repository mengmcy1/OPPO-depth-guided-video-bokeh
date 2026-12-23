"""Optional subject-relative calibration for a failed fixed background anchor.

No matching, flow, additional depth model, or rendered target is used. Keep
the original near/far focus commands and a single gain for the entire clip.
"""

import math

import numpy as np

from .ff_disparity import RADIUS
from .ff_rack import background_plane, reframe
from .ff_video_priors import focus_curve


def risk(profile, near, masks):
    """Track focus error, largest temporal step of guidance, saturation."""
    from .ff_video_priors import focus_cost

    delta = max(
        (
            float(np.abs(np.subtract(a, b, dtype="i2")).mean()) * RADIUS * 0.8 / 255.0
            for a, b in zip(profile, profile[1:])
        ),
        default=0.0,
    )
    return dict(
        focus_cost=focus_cost(profile, masks, near, RADIUS),
        largest_step=delta,
        clip_fraction=float(np.mean((profile == 0) | (profile == 255))),
    )


def dominates(reference, candidate):
    keys = ("focus_cost", "largest_step", "clip_fraction")
    if any(d[k] is None or not np.isfinite(d[k]) for k in keys for d in (reference, candidate)):
        return False
    return all(candidate[k] <= reference[k] for k in keys) and any(candidate[k] < reference[k] for k in keys)


def conservative_profile(q, masks):
    """Only act on an invalid focal interval, with no new control penalty."""
    from .ff_video_priors import lens_profile

    base = lens_profile(q, masks)
    try:
        proposed, diagnostic = guarded_profile(q, masks)
    except ValueError as exc:
        if str(exc) != "Subject and background disparities are indistinguishable":
            raise
        return base, dict(mode="original", reason="missing positive relative span")
    if diagnostic["mode"] == "original":
        return base, diagnostic
    before = risk(*base[:2], masks)
    after = risk(*proposed[:2], masks)
    use = dominates(before, after)
    diagnostic.update(mode="relative" if use else "original", before=before, after=after)
    return (proposed if use else base), diagnostic


def relative_gap(q, focus, masks):
    """Median of (subject disparity in this frame - untracked disparity).

    Ignore non-positive differences. Weight images by valid pixel count.
    Use the exact two middle ranks, including for even numbers of samples.
    This statistic remains unchanged by frame-wise additive shifts.
    """
    if (
        q.ndim != 3
        or q.shape != masks.shape
        or focus.shape != (len(q),)
        or q.dtype != np.uint8
        or masks.dtype != bool
    ):
        raise ValueError("Expected matched byte disparity, track and subject anchor")
    if not np.isfinite(focus).all() or (focus < 0).any() or (focus > 1).any():
        raise ValueError("Invalid anchor")
    values = []
    mass = []
    for frame, mask, anchor in zip(q, masks, focus, strict=True):
        n = int(math.ceil(float(anchor) * 255.0))
        hist = np.bincount(frame[~mask], minlength=256)[:n]
        marked = np.flatnonzero(hist)
        values.extend((anchor - marked / 255.0).tolist())
        mass.extend(hist[marked].tolist())
    if not mass:
        raise ValueError("No observed background behind the focus")
    total = sum(mass)
    ids = np.argsort(values)
    counts = np.cumsum(np.asarray(mass, dtype=np.int64)[ids])
    mid = np.searchsorted(counts, [(total + 1) // 2, total // 2 + 1])
    gap = float(np.asarray(values)[ids[mid]].mean())
    if gap < 1.0 / 255.0:
        raise ValueError("Subject and background disparities are indistinguishable")
    return gap, total


def centered(q, focus, gain, near):
    delta = near[:, None, None].astype("f")
    v = np.empty_like(q)
    for i, z in enumerate(q):
        x = delta[i] + (z.astype("f") / 255.0 - focus[i]) * gain
        v[i] = np.rint(np.clip(x, 0, 1) * 255.0).astype(np.uint8)
    return v


def guarded_profile(q, masks, *, always=False):
    """Same failure condition as reframe. The fallback changes the whole clip.

    Never change radius, amount, tracking or the raw disparity feeding Query.
    Refuse unidentifiable inputs rather than fabricating a background.
    """
    focus = focus_curve(q, masks)
    far, n = background_plane(q, focus, masks)
    bad = focus - far < 1.0 / 255.0
    mode = bool(always or bad.any())
    info = dict(invalid=int(bad.sum()), far=far, mode="relative" if mode else "original", pixels=n)
    if not mode:
        return reframe(q, focus, masks, far, 8.0, RADIUS), info
    gap, count = relative_gap(q, focus, masks)
    if n != count:
        raise ValueError("Inconsistent farther support")
    span = 8.0 / RADIUS
    target = 0.5 * (1.0 - span)
    near = np.full(len(q), 1.0 - target)
    info.update(gap=gap)
    return (centered(q, focus, span / gap, near), near, target), info
