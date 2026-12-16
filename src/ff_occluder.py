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
