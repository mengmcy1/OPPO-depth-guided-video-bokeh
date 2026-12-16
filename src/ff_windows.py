"""Combine independent predictions for identical sensor observations at a window boundary."""

import itertools
import math


def bridge_ranges(ranges, length):
    """One extra window per cut. Never bridge distinct videos."""
    for (_, stop), (start, end) in itertools.pairwise(ranges):
        if start != stop:
            raise ValueError("Expected adjacent base windows")
        yield start - (length + 1) // 2, min(end, start + length // 2), start


def bridge_fraction(frame, start, end, seam):
    if not start <= frame < end or not start < seam < end:
        raise ValueError("Out of window")
    radius = seam - start if frame < seam else end - seam
    return math.cos(math.pi * 0.5 * (frame + 0.5 - seam) / radius) ** 2


def reconcile(base, bridge, alpha):
    """Blend inverse depths on the same image grid, never warp one time into another."""
    if not 0 <= alpha <= 1:
        raise ValueError("Invalid blend fraction")
    if alpha == 0:
        return base
    if alpha == 1:
        return bridge
    out = dict(base)
    for name in ("z", "z2", "base"):
        out[name] = 1.0 / ((1.0 - alpha) / base[name] + alpha / bridge[name])
    for name in ("K", "prob", "rear"):
        out[name] = base[name] * (1.0 - alpha) + alpha * bridge[name]
    if alpha >= 0.5:
        out["tears"] = bridge["tears"]
    return out


def merge_windows(observations):
    """Flush frames in order with at most two overlapping estimates in memory per frame."""
    pending = {}
    next_frame = 0
    for row, i, rgb, fields in observations:
        while next_frame < row["start"]:
            yield _frame(pending.pop(next_frame), next_frame)
            next_frame += 1
        entry = pending.setdefault(i, {"rgb": rgb})
        if "seam" in row:
            if "overlap" in entry:
                raise ValueError("Two bridge windows for one observation")
            entry["overlap"] = (row, fields)
        else:
            if "base" in entry:
                raise ValueError("Two base windows for one observation")
            entry["base"] = fields
    for i in sorted(pending):
        if i != next_frame:
            raise ValueError("Missing frame")
        yield _frame(pending[i], i)
        next_frame += 1


def _frame(entry, i):
    fields = entry["base"]
    if "overlap" in entry:
        r, extra = entry["overlap"]
        fields = reconcile(fields, extra, bridge_fraction(i, r["start"], r["end"], r["seam"]))
    return i, entry["rgb"], fields
