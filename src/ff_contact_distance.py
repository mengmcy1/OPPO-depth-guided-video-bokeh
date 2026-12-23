"""Estimate a near surface's overlap with the depth range of the tracked object.

A geometry-only intervention. Calibrate the accepted near sheet in the
same relative-disparity units as the feed-forward scene, before specifying
a focus or a lens. Never infer color from a depth correspondence.
"""

from dataclasses import replace

import cv2
import numpy as np
import torch


def sensed_interval(guide, track):
    z = guide[track]
    if not len(z) or not np.isfinite(z).all():
        raise ValueError("Cannot estimate the observed depth span of an empty subject")
    return tuple(np.quantile(z, [0.05, 0.95]))


def compression(v):
    """Smooth a confidence, with full correction only for a clear majority."""
    x = float(np.clip((v - 0.25) * 2.0, 0.0, 1.0))
    return (3.0 - 2.0 * x) * x * x


def view_info(z, interval, anchor):
    lo, hi = interval
    return [float(np.median(z)) - float(anchor), float(np.mean((z >= lo) & (z <= hi)))]


def evidence(rgb, guides, track, anchors, t, neighbors, flows, opacity):
    """One geometric vote per stable source view, with no color replacement.

    A return error and RGB residual are checked at the same transported
    points. A sparse or mismatched view cannot push the surface backward.
    Components below 12 opaque samples abstain completely.
    """
    h, w = opacity.shape
    if len(neighbors) != len(flows) or len(set(neighbors)) != len(neighbors) or t in neighbors:
        raise ValueError("Require distinct source frames")
    if (
        rgb.shape != (len(guides), h, w, 3)
        or guides.shape != track.shape
        or rgb.dtype != np.uint8
        or track.dtype != bool
    ):
        raise ValueError("Use co-registered RGB8, normalized disparity and a Boolean track")
    n, cc, stats, _ = cv2.connectedComponentsWithStats((opacity > 0).astype("uint8"))
    selected = np.flatnonzero((stats[:, cv2.CC_STAT_AREA] >= 12) & (np.arange(n) > 0))
    hits = {}
    for i in selected:
        x, y, width, height, _ = stats[i]
        yy, xx = np.nonzero(
            (cc[y : y + height, x : x + width] == i) & (opacity[y : y + height, x : x + width] >= 0.9)
        )
        if len(yy) >= 12:
            hits[int(i)] = (y + yy, x + xx)
    if not hits:
        return cc, {}
    intervals = {i: sensed_interval(guides[i], track[i]) for i in [t, *neighbors]}
    rows = {}
    for i, (y, x) in hits.items():
        xy = np.column_stack([x, y]).astype("f")
        origin = rgb[t, y, x].astype("f")
        direct = view_info(guides[t, y, x], intervals[t], anchors[t])
        sources = []
        for j, flow in zip(neighbors, flows, strict=True):
            forward, reverse = flow
            uv = forward[y, x] + xy

            def read(z):
                # Use two-dimensional query grids so there is no 32767-row
                # remap limit even on a large component.
                return np.concatenate(
                    [
                        cv2.remap(z, u[None], None, cv2.INTER_LINEAR)[0]
                        for u in np.array_split(uv, 1 + len(uv) // 32000)
                    ]
                )

            err = np.linalg.norm(uv + read(reverse) - xy, axis=1)
            valid = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] < h - 1)
            valid &= (err < 1.5) & (abs(read(rgb[j]) - origin).mean(1) < 25.5)
            if int(valid.sum()) < max(12, 0.25 * len(y)):
                continue
            sources.append(view_info(read(guides[j])[valid], intervals[j], anchors[j]))
        votes = [direct, *sources]
        measured = float(np.median([q[0] for q in votes]))
        score = float(np.median([q[1] for q in votes])) if len(sources) >= 2 else 0.0
        rows[i] = dict(
            count=len(y),
            offset=direct[0],
            overlap=direct[1],
            votes=len(sources),
            consensus=score,
            median=measured,
        )
    return cc, rows


def bounded_band(axes, gap):
    """At least three axial standard deviations between the center and actor.

    The minimum supported by the trained Gaussian parameterization remains
    finite. Only reduce a learned width. Keep both tangents and density.
    """
    minimum = 0.025 * np.exp(-2.5)
    cap = torch.log((gap / 3.0).clamp_min(minimum) / 0.025) / 2.5
    return torch.cat((axes[:5], torch.minimum(axes[5], cap.clamp(-1.0, 1.0))[None]))


def adjust(scene, labels, stats, units, *, use_neighbors=True, limit=True, width_only=False):
    """Shrink only overestimated positive separation. Do not reverse layer order."""
    if scene.blocker_axes is None:
        return scene
    if not np.isfinite(units) or units <= 0:
        raise ValueError("Invalid relative scale")
    color, d = scene.blocker
    if labels.shape != d.shape:
        raise ValueError("Bad component grid")
    z = d
    axes = scene.blocker_axes
    if not width_only:
        fields = np.zeros((int(labels.max()) + 1, 2), "f")
        for idx, row in stats.items():
            score = row["consensus"] if use_neighbors else row["overlap"]
            delta = row["median"] if use_neighbors else row["offset"]
            fields[idx] = [compression(score), max(0.0, delta) * units]
        if not fields[:, 0].any():
            return scene
        w, target = torch.as_tensor(fields[labels], device=d.device, dtype=d.dtype).unbind(-1)
        z = torch.lerp(d, torch.minimum(d, 1.0 + target), w)
    if limit:
        candidate = bounded_band(axes, z - 1.0)
        axes = candidate if width_only else torch.where((z < d)[None], candidate, axes)
    if torch.equal(d, z) and torch.equal(axes, scene.blocker_axes):
        return scene
    return replace(scene, blocker=(color, z), blocker_axes=axes)
