"""Separate an untracked near blocker before focusing the moving subject.

The foreground network already predicts the exposure of the subject. Its
inferred backing may include a nearby occluder. This optional experiment
estimates another semi-transparent sheet, with signed depth referenced
to the tracked surface rather than to the requested focus.
"""

import torch
from torch.nn import functional as F

from .ff_defocus import box, smooth
from .ff_rack import Blocker, Exposure, observation
from .ff_shutter import feasible


def gather(values, weights, fallback, widths):
    features = torch.cat((values * weights, weights), 1)
    estimate = fallback
    for width in widths:
        votes = box(features, width)
        support = votes[:, -1:]
        valid = votes[:, :-1] / support.clamp_min(1.0e-6)
        estimate = torch.lerp(estimate, valid, smooth(support / 0.08))
    return estimate


def block(scene, opacity, radius, *, inferred=None):
    if scene.blocker is not None:
        raise ValueError("Expected one original foreground")

    def chw(x):
        return x.permute(2, 0, 1)[None]

    def hwc(x):
        return x[0].permute(1, 2, 0).contiguous()

    a = opacity.clamp(0, 1)
    # Extrapolate each surface behind the blocker. Avoid a new matte edge
    # where the physical blocker should hide the tracked object.
    excluded = F.max_pool2d(a, 5, 1, 2)
    reliable = (1 - excluded).square()
    orig = chw(observation(scene))
    last = chw(scene.backing)
    mid = chw(scene.foreground)
    gap = scene.gap[None, None]
    bundle = torch.cat((mid, last, gap), 1)
    estimate = gather(bundle, reliable, bundle, (65, 33, 17))
    pm, alpha, bg, sep = estimate.split((3, 1, 3, 1), 1)
    alpha = alpha.clamp(0, 1)
    estimate_color = pm + (1 - alpha) * bg
    if inferred is not None:
        estimate_color = torch.lerp(inferred, estimate_color, smooth((a - 0.80) / 0.19))
    # Premultiplied colors on *all three* layers must sum to the raw
    # observation at zero aperture, even next to a missed or partial edge.
    residual, emission = feasible(orig, estimate_color, a)
    amount = smooth(a / 0.85)
    cover = torch.lerp(mid[:, 3:], alpha, amount)
    bottom = torch.lerp(last, bg, amount)
    rear, front = feasible(residual, bottom, cover)
    active = a > 0
    rear = torch.where(active, rear, last)
    layer = torch.where(active, torch.cat((front, cover), 1), mid)
    rear_gap = torch.lerp(gap, sep, amount)
    # The near sheet needs a depth on transparent edge samples as well.
    # This supplies local neighbors for prefiltering, without adding opacity.
    span = gather(radius.clamp_min(0), a.square(), radius.clamp_min(0), (65, 25))
    closest = Blocker(hwc(torch.cat((emission, a), 1)), span[0, 0])
    return Exposure(hwc(layer), hwc(rear), rear_gap[0, 0], scene.anchor, scene.strength, closest)


def without_own_rim(signed, mask, *, reach=12, margin=1.0, core=7, regrow=9, solid=13):
    """Do not read the subject's own depth, spilled over its outline, as an occluder.

    A wheel can be nearer than the focus, which is one depth for the whole subject.
    An occluder has to be nearer than the piece of subject it touches. Pixels next
    to the subject that are not stay only if they border a solid nearer object, or
    are part of something wider than a spilled rim, such as a trunk in front.
    """
    inside = (mask > 0.5).to(signed)
    size = 2 * reach + 1
    sums = F.avg_pool2d(torch.cat((inside, inside * signed), 1), size, 1, reach, count_include_pad=False)
    beside = (inside < 0.5) & (sums[:, :1] > 0.01)
    spilled = beside & (signed - sums[:, 1:] / sums[:, :1].clamp_min(1e-4) < margin)
    front = (inside < 0.5) & (signed > 1.0)

    def opened(where, width, extra):
        kept = -F.max_pool2d(-where.to(signed), width, 1, width // 2)
        return F.max_pool2d(kept, width + 2 * extra, 1, width // 2 + extra) > 0.5

    kept = opened(front & ~spilled, core, regrow) | opened(front, solid, regrow)
    return torch.where(spilled & ~kept, signed.clamp_max(0), signed)


def add_near(scene, model, raw, mask, signed):
    if model == "depth":
        observed = (1.0 - mask) * smooth((signed - 0.25) / 1.5)
        return block(scene, observed, signed)
    if model.skip_own_rim:
        signed = without_own_rim(signed, mask)
    pred = model(raw, mask, signed)
    return block(scene, pred.opacity, pred.radius, inferred=pred.sharp)


def hypotheses(scene, net, raw, mask, signed):
    yield "threshold", add_near(scene, "depth", raw, mask, signed)
    pred = net(raw, mask, signed)
    yield "net", block(scene, pred.opacity, pred.radius, inferred=pred.sharp)
    yield "net_alpha", block(scene, pred.opacity, signed, inferred=pred.sharp)


def crossing_size(q, mask, focus):
    """Area of a connected nearer region flanked by the tracked subject.

    Use a 320-long-side grid. One reference blur pixel is 1 / RADIUS in
    byte-normalized disparity, independent of rendering resolution.
    """
    import cv2
    import numpy as np

    from .ff_disparity import RADIUS

    if q.ndim != 2 or mask.shape != q.shape or mask.dtype != bool or q.dtype != np.uint8 or not 0 <= focus <= 1:
        raise ValueError("Expected aligned byte disparity and a foreground track")
    h, w = q.shape
    size = tuple(max(1, round(value * 320 / max(h, w))) for value in (w, h))
    depth = cv2.resize(q.astype("f"), size, interpolation=cv2.INTER_AREA) * (RADIUS / 255)
    fill = cv2.resize(mask.astype("f"), size, interpolation=cv2.INTER_AREA)
    mask = supported_cells(fill, depth, focus * RADIUS).astype("uint8")
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0


def supported_cells(fill, depth, reference):
    """320-grid depth and focus are expressed in 720p reference blur pixels."""
    import numpy as np

    near = (fill <= 0.25) & (depth > reference + 1)
    if not near.any():
        return near
    # Infinite disparity excludes unsupported, off-sensor or mixed endpoints.
    side = np.pad(np.where(fill >= 0.75, depth, np.inf), 16, constant_values=np.inf)
    h, w = near.shape
    witness = np.zeros_like(near)
    for extent in (2, 4, 8, 16):
        for axis in range(8):
            dy, dx = np.rint(extent * np.array([np.sin(axis * np.pi / 8), np.cos(axis * np.pi / 8)])).astype(
                int
            )
            a = side[16 + dy : 16 + dy + h, 16 + dx : 16 + dx + w]
            b = side[16 - dy : 16 - dy + h, 16 - dx : 16 - dx + w]
            witness |= depth > np.maximum(a, b) + 1
    return witness & near


def use_blocker(q, masks, anchors):
    """One clip-wide decision based on evidence before the focus move.

    Require support over a disk of radius two grid cells for three
    consecutive frames. Do not use annotation or any rendered image.
    """
    import math

    counts = [crossing_size(frame, mask, float(f)) for frame, mask, f in zip(q, masks, anchors, strict=True)]
    score = max((min(counts[i : i + 3]) for i in range(len(counts) - 2)), default=0)
    return score >= math.pi * 4, counts


def adaptation_maps(mask, candidate, baseline=None, *, signed=None, radius=None, components=False):
    """Evaluate local support for an intervention without changing the clip-wide gate.

    The two sides here only need RGB-derived track support. Require a
    seed of the same area as the sequence decision before growing along
    connected components of the estimated near opacity.
    """
    import math

    import cv2
    import numpy as np

    if (
        mask.ndim != 2
        or mask.dtype != bool
        or (signed is None and (baseline is None or baseline.shape != mask.shape))
        or candidate.shape != mask.shape
    ):
        raise ValueError("Mismatched layer grids")
    h, w = mask.shape
    scale = max(h, w) / 320.0
    size = max(1, round(w / scale)), max(1, round(h / scale))
    values = cv2.resize(mask.astype("f"), size, interpolation=cv2.INTER_AREA)
    if signed is None:
        interior = np.pad(values >= 0.75, 16)
        seed = np.zeros_like(values, bool)
        rows, cols = seed.shape
        for span in (2, 4, 8, 16):
            for j in range(8):
                y, x = np.rint(span * np.array([np.sin(j * np.pi / 8), np.cos(j * np.pi / 8)])).astype(int)
                seed |= (
                    interior[16 + y : 16 + y + rows, 16 + x : 16 + x + cols]
                    & interior[16 - y : 16 - y + rows, 16 - x : 16 - x + cols]
                )
    else:
        if radius is None or radius.shape != mask.shape or signed.shape != mask.shape:
            raise ValueError("Missing lens support or shape mismatch")
        delta = cv2.resize(signed.astype("f"), size, interpolation=cv2.INTER_AREA) * (1280 / max(h, w))
        seed = supported_cells(values, delta, 0.0)
    gaps = (
        cv2.resize((seed & (values <= 0.25)).astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST_EXACT) > 0
    )
    active = candidate > 0.5
    count, labels, stats, _ = cv2.connectedComponentsWithStats(active.astype("uint8"), connectivity=8)
    n = np.bincount(labels[gaps], minlength=count)
    kept = n >= math.pi * (scale * 2) ** 2
    kept[0] = False

    def band(y):
        spread = cv2.dilate(y.astype("f"), np.ones((3, 3), "uint8"))
        return cv2.GaussianBlur(spread, (5, 5), 0.8)

    if signed is not None:
        # Erode by the circle at the original subject focus. An intact
        # inner core argues for preserving the original layer. Only a
        # one-pixel transition is needed at the sampling boundary.
        depth = cv2.distanceTransform(active.astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        thick = np.zeros(count, dtype=np.float32)
        ids = labels[active]
        np.maximum.at(thick, ids, depth[active])
        mean_radius = np.bincount(ids, weights=radius[active], minlength=count) / stats[
            :, cv2.CC_STAT_AREA
        ].clip(min=1)
        u = np.clip(mean_radius + 1 - thick, 0.0, 1.0)
        risk = u * u * (3 - 2 * u)
        if components:
            return labels, kept, risk, stats[:, cv2.CC_STAT_AREA]
        return {"witness": band(kept[labels]), "thin": band((kept * risk)[labels])}

    overlap = np.bincount(labels.ravel(), weights=baseline.ravel(), minlength=count) / stats[
        :, cv2.CC_STAT_AREA
    ].clip(min=1)
    fraction = (1 - overlap).clip(0, 1).astype("f")

    return {"gap": band(gaps), "component": band(kept[labels]), "uncertain": band((kept * fraction)[labels])}


def local_variants(track, raw, old, candidate, *, signed=None, scheduled=None):
    """Blend estimates before shifting the layers, not once they have been rendered."""

    def array(x):
        return x[0, 0].detach().cpu().numpy()

    extras = {} if signed is None else dict(signed=array(signed), radius=array(candidate.radius))
    weights = adaptation_maps(array(track) > 0.5, array(candidate.opacity), array(old.opacity), **extras)
    if scheduled is not None:
        weights["tracked"] = scheduled
    for key, values in weights.items():
        if signed is not None and not values.any():
            yield key, old
            continue
        yield key, blend_estimates(raw, old, candidate, values)


def blend_estimates(raw, old, candidate, values):
    """Interpolate opacity, depth and estimated backing; preserve the original exposure."""
    fraction = raw.new_tensor(values)[None, None].clamp(0, 1)
    a = torch.lerp(old.opacity, candidate.opacity, fraction)
    r = torch.lerp(old.radius, candidate.radius, fraction)
    base = torch.lerp(old.sharp, candidate.sharp, fraction)
    from .aperture_renderer import srgb_to_linear

    sharp, pm = feasible(srgb_to_linear(raw), base, a)
    return old._replace(opacity=a, radius=r, premultiplied=pm, sharp=sharp)
