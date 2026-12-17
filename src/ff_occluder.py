"""Local two-sided near-surface support for occluders outside a tracked subject."""

import numpy as np


def near_consensus(fields, mask, source, focus, lens_px):
    """Change inverse depth only when two colour-compatible supports flank the centre.

    Work on the actual sensor grid, with undirected probes at three distances.
    Colour, focus, subject and background points lacking near evidence stay fixed.
    """
    z = fields["z"]
    coc = (1 / z - 1 / float(focus)) * lens_px
    usable = (~mask) & (coc > 1.0)
    y, x = np.where(usable)
    if len(y) == 0:
        return fields, 0
    base = coc[y, x]
    colour = source[y, x].astype("f") / 255.0
    weight = np.zeros_like(base)
    total = np.zeros_like(base)
    # Opposite endpoints must agree on one near layer. A single edge with one
    # near and one distant sample must not qualify.
    for theta in np.arange(12) * (np.pi / 12):
        votes = np.zeros_like(base)
        sums = np.zeros_like(base)
        n = np.zeros_like(base)
        for scale in [0.016, 0.032, 0.048]:
            d = scale * max(mask.shape)
            dy, dx = round(d * np.sin(theta)), round(d * np.cos(theta))
            ok = (y >= abs(dy)) & (y + abs(dy) < z.shape[0]) & (x >= abs(dx)) & (x + abs(dx) < z.shape[1])
            ids = np.flatnonzero(ok)
            a, b = y[ids] - dy, x[ids] - dx
            c, e = y[ids] + dy, x[ids] + dx
            gap = np.abs(coc[a, b] - coc[c, e])
            valid = usable[a, b] & usable[c, e] & (gap < 1.0)
            a, b, c, e, ids = [v[valid] for v in (a, b, c, e, ids)]
            ca = source[a, b].astype("f") / 255.0
            cb = source[c, e].astype("f") / 255.0
            diff = np.square(ca - cb).mean(-1) / (0.06**2) + np.square((ca + cb) * 0.5 - colour[ids]).mean(
                -1
            ) / (0.10**2)
            w = np.exp(-0.5 * diff) * (1 - gap[valid] ** 2)
            n[ids] += w > 0.12
            votes[ids] += w
            sums[ids] += w * 0.5 * (coc[a, b] + coc[c, e])
        wins = (n >= 2) & (votes > weight)
        weight[wins] = votes[wins]
        total[wins] = sums[wins]
    target = total / np.maximum(weight, 1.0e-6)
    alpha = np.clip((weight - 0.25) / 1.25, 0.0, 1.0) * np.clip((np.abs(base - target) - 0.5) / 1.0, 0.0, 1.0)
    hit = alpha > 0
    if not hit.any():
        return fields, 0
    adjusted = base + alpha * (target - base)
    front = z.copy()
    front[y[hit], x[hit]] = 1 / (adjusted[hit] / lens_px + 1 / float(focus))
    return dict(fields, z=front, z2=np.maximum(fields["z2"], front)), int(hit.sum())


def temporal_near(fields, mask, source, focus, lens_px, neighbours):
    """Reject an isolated signed-radius excursion with two independent RGB matches.

    Optical flow is a search centre only. Candidate selection never sees depth.
    Use observed colour on both sides of the current time and require both
    depths to support the same nearer surface. Never copy neighbouring RGB.
    """
    z = fields["z"]
    radius = lens_px * (1.0 / z - 1.0 / focus)
    y, x = np.where((~mask) & (radius > 1.0))
    if len(neighbours) != 2 or not len(y):
        return fields, 0
    colour = source[y, x].astype("f")
    estimates = []
    accepted = np.ones(len(x), bool)
    h, w = z.shape
    for flow, other, tracked, other_radius in neighbours:
        dx, dy = np.rint(flow[y, x]).astype("int32").T
        u, v = x + dx, y + dy
        best = np.full(len(x), np.inf, dtype="f")
        proposal = np.zeros(len(x), dtype="f")
        for dv in (-6, -3, 0, 3, 6):
            for du in (-6, -3, 0, 3, 6):
                yy, xx = v + dv, u + du
                inside = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
                yy = yy.clip(0, h - 1)
                xx = xx.clip(0, w - 1)
                residual = np.square(colour - other[yy, xx]).mean(-1) + 2.0 * (du * du + dv * dv)
                update = inside & (~tracked[yy, xx]) & (residual < best)
                proposal[update] = other_radius[yy[update], xx[update]]
                best[update] = residual[update]
        accepted &= (best < 20.0**2) & (proposal > 2.0)
        estimates.append(proposal)
    first, second = estimates
    gap = abs(first - second)
    candidate = (first + second) * 0.5
    diff = abs(candidate - radius[y, x])
    # Both neighbours must give a narrower interval than the excursion.
    alpha = accepted * np.clip((1.8 - gap) / 0.8, 0.0, 1.0) * np.clip((diff - 1.0), 0.0, 1.0)
    selected = alpha > 0
    if not selected.any():
        return fields, 0
    revised = radius[y, x] + alpha * (candidate - radius[y, x])
    front = z.copy()
    front[y[selected], x[selected]] = 1.0 / (revised[selected] / lens_px + 1.0 / focus)
    return dict(fields, z=front, z2=np.maximum(front, fields["z2"])), int(selected.sum())


def focal_backing(back, focus, distance):
    """Diagnostic prior. Outside the tracked subject put rear depth at least at focus.

    If the visible surface is farther than focus, z2 >= z already satisfies
    the bound. Leave the colour fixed to measure the depth effect separately.
    This is a hypothesis about occluders, not measured hidden geometry.
    """
    if isinstance(back, np.ndarray):
        return np.where(distance < 0, np.maximum(back, focus), back)
    import torch

    return torch.where(distance < 0, back.clamp_min(float(focus)), back)


def near_support(signed, d):
    """Near-side exclusion used by the shutter model.

    The tracked subject need not be foremost. Use signed disparity before
    subject protection and allow only exterior samples to flag an occluder.
    """
    import torch
    from torch.nn import functional as F

    from .ff_defocus import smooth

    near = torch.where(d < 0, signed, torch.zeros_like(signed))
    return smooth((F.max_pool2d(near, 17, 1, 8) - 1.0) / 2.0)


def keep_optical(prediction, base, signed, d):
    """Trust the physical image near occluders, with a smooth radius transition."""
    import torch

    return torch.lerp(prediction, base, near_support(signed, d))


def extend_focus(rgb, z, back, rear, d, focus, lens):
    """Add the focused layer underneath a closer occluder.

    For a front splat a radius r in front of focus, only a strip of roughly
    r pixels can be uncovered. Use the first supported neighbourhood in the
    tracked region as a colour donor. The new points have zero nominal CoC.
    All fields except rear depth and radiance remain frozen. No GT labels
    or future frames are used. z and lens are at the actual aperture.
    """
    import torch

    from .ff_defocus import box, smooth

    r = (z.reciprocal() - 1.0 / float(focus)) * lens
    # Signed distance is measured between pixel centres.
    band = (d < 0) & (r > 0.5) & (r + d > -1.0)
    confidence = smooth(r - 0.5) * smooth(r + d + 1.0)
    supported = (d > 1).float()
    values = torch.cat((supported[None], (rgb * supported[..., None]).movedim(2, 0)), 0)[None]
    colour = torch.zeros_like(rgb)
    mass = torch.zeros_like(r)
    for width in (7, 15, 31, 63):
        stats = box(values, width)[0]
        w = stats[0]
        choose = band & (mass < 0.08) & (w > mass)
        mass = torch.where(choose, w, mass)
        colour = torch.where(
            choose[..., None], stats[1:].movedim(0, 2) / w.clamp_min(1.0e-6)[..., None], colour
        )
    g = confidence * smooth(mass / 0.08)
    rho = torch.lerp(back.reciprocal(), torch.full_like(back, 1.0 / float(focus)), g)
    new_depth = torch.where(g > 0, torch.maximum(z, rho.reciprocal()), back)
    return new_depth, torch.lerp(rear, colour, g[..., None])
