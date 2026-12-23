"""Scene-level calibration only for a repeatedly interrupted near surface.

The observer reads registered RGB, predicted disparity and the original
motion-sheet geometry. It neither extends a missed detection nor copies
a neighbor's appearance. The two interventions keep the old layer order.
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np
import torch

from .ff_contact_distance import bounded_band
from .ff_step_history import previous_map


@dataclass(frozen=True)
class Part:
    index: int
    xy: np.ndarray
    guide: float
    estimated: float


def components(coverage, observed, estimated):
    if not (coverage.shape == observed.shape == estimated.shape) or coverage.ndim != 2:
        raise ValueError("Mismatched sensors")
    if coverage.dtype != np.uint8:
        raise TypeError("Expected byte coverage")
    n, cc, sizes, _ = cv2.connectedComponentsWithStats((coverage >= 128).astype("uint8"))
    parts = {}
    for i in range(1, n):
        x, y, w, h, count = sizes[i]
        if count < 128:
            continue
        area = np.s_[y : y + h, x : x + w]
        sy, sx = np.nonzero((cc[area] == i) & (coverage[area] >= 230))
        if len(sy) < 128:
            continue
        yy, xx = sy + y, sx + x
        xy = np.stack([xx, yy], 1).astype("f")
        # Deterministic, bounded set of correspondence queries per surface.
        if len(xy) > 8192:
            xy = xy[np.linspace(0, len(xy) - 1, 8192, dtype=int)]
        parts[i] = Part(i, xy, float(np.median(observed[yy, xx])), float(np.median(estimated[yy, xx])))
    return cc, parts


def mutual_support(src, dst, uv, src_regions, dst_regions, dst_labels):
    """Transport a component as a set. Along-edge phase is not required."""
    best = {}
    for i, region in src_regions.items():
        a = region.xy.astype(int)
        x, y = a[:, 0], a[:, 1]
        pts = uv[y, x][None]
        values = cv2.remap(dst_labels, pts, None, cv2.INTER_NEAREST)[0]
        idx = int(np.bincount(values).argmax())
        if idx not in dst_regions or np.count_nonzero(values == idx) <= len(x) / 2:
            continue
        other = dst_regions[idx]
        if abs(region.guide - other.guide) > 1.0:
            continue
        b = other.xy.astype(int)
        color = np.median(src[y, x], 0)
        donor = np.median(dst[b[:, 1], b[:, 0]], 0)
        if np.abs(color - donor).mean() < 25.5:
            best[i] = idx
    return best


def observed_links(raw, signed, labels, parts, *, area=False):
    """Associate material through at most three missing detections.

    Only an adjacent, stable material match spanning an on/off edge of
    the detector counts toward a transition. A farther view may connect
    two pieces of a track, but cannot create another transition.
    """
    n = len(raw)
    gray = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in raw]
    links = []
    events = []
    for j, curr in enumerate(parts):
        if not curr:
            continue
        for step in (-1, 1):
            adjacent = j + step
            if not 0 <= adjacent < n:
                continue
            destination = next(
                (k for k in range(adjacent, j + 5 * step, step) if 0 <= k < n and parts[k]), None
            )
            todo = {adjacent} if labels[adjacent] is None else set()
            if destination is not None and destination > j:
                todo.add(destination)
            for k in sorted(todo):
                uv, ok = previous_map(gray[j], gray[k])
                if area and labels[k] is not None:
                    f = mutual_support(raw[j], raw[k], uv, curr, parts[k], labels[k])
                    if f:
                        vu, _ = previous_map(gray[k], gray[j])
                        b = mutual_support(raw[k], raw[j], vu, parts[k], curr, labels[j])
                        for a, candidate in f.items():
                            if b.get(candidate) == a:
                                links.append(((j, a), (k, candidate)))
                for i, c in curr.items():
                    y, x = c.xy[:, 1].astype(int), c.xy[:, 0].astype(int)
                    pts = uv[y, x]

                    def sample(img, method=cv2.INTER_LINEAR):
                        return cv2.remap(img, pts[None], None, method)[0]

                    reliable = ok[y, x] & (abs(sample(raw[k]).astype("f") - raw[j][y, x]).mean(1) < 25.5)
                    if reliable.sum() < max(12, 0.25 * len(x)):
                        continue
                    if labels[k] is None:
                        change = abs(sample(signed[k])[reliable] - signed[j][y, x][reliable])
                        if np.median(change) <= 1.0:
                            events.append(((j, i), min(j, k)))
                    else:
                        ids = sample(labels[k], cv2.INTER_NEAREST)[reliable]
                        target = int(np.bincount(ids).argmax())
                        if target in parts[k] and (ids == target).sum() > 0.5 * len(ids):
                            links.append(((j, i), (k, target)))
    return links, events


def resolve(parts, links, events):
    """Return canonical separation on flagged components only."""
    groups = {(j, i): {(j, i)} for j, row in enumerate(parts) for i in row}
    for a, b in links:
        if groups[a] is groups[b]:
            continue
        # No merge if two distinct components in one exposure would be joined.
        if {v[0] for v in groups[a]} & {v[0] for v in groups[b]}:
            continue
        group = groups[a] | groups[b]
        for key in group:
            groups[key] = group
    decisions = [{} for _ in parts]
    summaries = []
    for key, group in groups.items():
        if key != min(group):
            continue
        observations = sorted(group)
        changes = sorted({t for node, t in events if node in group})
        observed = np.array([parts[j][i].guide for j, i in observations])
        predicted = np.array([parts[j][i].estimated for j, i in observations])
        bias = float(np.median(predicted - observed))
        accepted = (
            len(observations) >= 3 and len(changes) >= 2 and bias >= 3.0 and float(np.median(observed)) >= 0.0
        )
        summaries.append(
            dict(
                track=[list(map(int, t)) for t in observations],
                switches=changes,
                guide=float(np.median(observed)),
                estimate=float(np.median(predicted)),
                bias=bias,
                active=accepted,
            )
        )
        if not accepted:
            continue
        times = np.array([k for k, _ in observations])
        for j, i in observations:
            decisions[j][int(i)] = max(0.0, float(np.median(observed[abs(times - j) <= 2])))
    return decisions, summaries


def calibrate(raw, signed, coverage, estimated, *, area=False):
    """Signed guide and estimated offset are in fixed, canonical pixel units."""
    n = len(raw)
    if not n == len(signed) == len(coverage) == len(estimated):
        raise ValueError("Observation lengths differ")
    if n < 3 or any(x.shape[:2] != signed[i].shape for i, x in enumerate(raw)):
        raise ValueError("Expected aligned video")
    activity = np.array([v is not None for v in coverage])
    if activity.sum() < 3 or np.diff(activity).sum() < 2:
        return [{} for _ in range(n)], []
    labels, parts = [], []
    for j, alpha in enumerate(coverage):
        cc, regions = components(alpha, signed[j], estimated[j]) if alpha is not None else (None, {})
        labels.append(cc)
        parts.append(regions)
    return resolve(parts, *observed_links(raw, signed, labels, parts, area=area))


def flanked(summaries, length):
    """Test a short contiguous pulse when both outer observations agree."""
    choices = [{} for _ in range(length)]
    for item in summaries:
        track = item["track"]
        times = [v[0] for v in track]
        if not 1 <= len(track) <= 2 or times[-1] - times[0] != len(track) - 1:
            continue
        if item["guide"] < 0 or item["bias"] < 3:
            continue
        if not {times[0] - 1, times[-1]}.issubset(item["switches"]):
            continue
        for j, i in track:
            choices[j][i] = item["guide"]
    return choices


def apply(scene, decisions, unit, *, thin=True):
    """Use the inferred component centers also on their soft transition pixels."""
    if not decisions:
        return scene
    if scene.blocker_axes is None or unit <= 0:
        raise ValueError("Missing motion geometry")
    rgba, z = scene.blocker
    alpha = (rgba[3].cpu().numpy() * 255.0).round().astype("uint8")
    n, cc = cv2.connectedComponents((alpha >= 128).astype("uint8"))
    target = np.full(n, np.nan, dtype="f")
    for index, value in decisions.items():
        if not 0 < int(index) < n or not np.isfinite(value) or value < 0:
            raise ValueError("Bad component")
        target[int(index)] = 1.0 + float(value) / unit
    # Closest core owns up to 3 soft collar pixels, as in motion_cover.
    dist, ids = cv2.distanceTransformWithLabels(
        (cc == 0).astype("uint8"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    lut = np.zeros(ids.max() + 1, dtype=int)
    lut[ids[cc > 0]] = cc[cc > 0]
    value = target[lut[ids]]
    valid = np.isfinite(value) & (alpha > 0) & (dist <= 3.5)
    active = torch.as_tensor(valid, device=z.device)
    proposal = torch.as_tensor(np.nan_to_num(value), dtype=z.dtype, device=z.device)
    updated = torch.where(active, torch.minimum(proposal, z), z)
    axes = scene.blocker_axes
    if thin:
        axes = torch.where(active[None], bounded_band(axes, updated - 1.0), axes)
    return replace(scene, blocker=(rgba, updated), blocker_axes=axes)


def scan(rgb, profile, masks, anchors, cover, raft, transform, unit, report, *, reuse):
    """Analyze near-sheet activations before semantic color recovery.

    Short clips reuse the exact CPU flow tensors during the second pass.
    For longer inputs avoid keeping the full collection of flows in RAM.
    Projection, Query, color and step networks still run once per frame.
    """
    from collections import deque

    from .ff_disparity import RADIUS
    from .ff_motion_cover import proposal, sensor_inputs
    from .ff_query_flow import batch_pairs, bidirectional_pairs
    from .ff_query_inference import resize
    from .ff_rack_near import gather

    if cover is None:
        raise ValueError("A trained motion layer is required")
    guide = [resize(x.astype("f") / 255.0) for x in profile]
    samples, estimates = [], []
    # Four two-way two-channel FP32 flow fields at 576p take 36 MiB/frame.
    # Recompute flow on long clips instead of keeping over 1 GiB of pairs.
    cache = deque() if len(rgb) * rgb.shape[1] * rgb.shape[2] * 64 <= 1 << 30 else None
    pairs = bidirectional_pairs if reuse else batch_pairs
    for j, ids, flows in pairs(rgb, raft, transform):
        if cache is not None:
            cache.append((j, ids, flows))
        images, alignment = sensor_inputs(rgb, masks, guide[j], anchors[j], unit, j, flows)
        hit = proposal(cover, images, alignment, masks[j])
        if hit is None:
            samples.append(None)
            estimates.append(None)
            continue
        _, _, opacity, lead = hit
        opacity = opacity.clamp(0, 1)
        z = (lead * unit).clamp_min(0)
        offset = gather(z, opacity.square(), z, (65, 25))[0, 0]
        samples.append(np.rint(opacity[0, 0].cpu().numpy() * 255.0).astype("uint8"))
        estimates.append(np.rint(offset.cpu().numpy() * 256.0).astype("i2").astype("f") / 256.0)
    signed = [(q - float(a)) * (0.8 * RADIUS) for q, a in zip(guide, anchors, strict=True)]
    decisions, tracks = calibrate(rgb, signed, samples, estimates, area=True)
    if report.get("brief", False):
        added = flanked(tracks, len(samples))
        for normal, brief in zip(decisions, added, strict=True):
            normal.update(brief)
        report["brief_zero_based"] = [j for j, row in enumerate(added) if row]
        report["observations"] = tracks
    report.update(
        tracks=len(tracks),
        qualified=sum(int(m["active"]) for m in tracks),
        active_zero_based=[i for i, v in enumerate(decisions) if v],
        cached_flow=cache is not None,
    )

    def frames():
        while cache:
            yield cache.popleft()

    return decisions, frames() if cache is not None else None
