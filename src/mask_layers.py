"""Non-learned two-surface diagnostic using only predicted depth and instance IDs."""

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve


def harmonic(rho, unknown, anchors):
    """4-neighbour Dirichlet extension, zero flux at image and excluded edges.

    Disconnected unanchored components return NaN, never a guessed rear depth.
    """
    out = np.full_like(rho, np.nan)
    active = ndimage.binary_propagation(anchors, mask=unknown | anchors) & unknown
    y, x = np.where(active)
    n = len(y)
    if not n:
        return out
    index = np.full(rho.shape, -1, np.int32)
    index[y, x] = np.arange(n)
    degree = np.zeros(n)
    rhs = np.zeros(n)
    rows, cols = [], []
    for i, j in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        v, u = y + i, x + j
        a = np.flatnonzero((v >= 0) & (u >= 0) & (v < rho.shape[0]) & (u < rho.shape[1]))
        b = index[v[a], u[a]]
        rows.append(a[b >= 0])
        cols.append(b[b >= 0])
        degree[rows[-1]] += 1
        fixed = a[anchors[v[a], u[a]]]
        degree[fixed] += 1
        rhs[fixed] += rho[v[fixed], u[fixed]]
    edges = np.concatenate(rows)
    laplace = sparse.diags(degree, format="csr") - sparse.csr_matrix(
        (np.ones(len(edges)), (edges, np.concatenate(cols))), shape=(n, n)
    )
    out[y, x] = spsolve(laplace, rhs)
    return out


def near_plane(rho, mask):
    y, x = np.where(mask)
    target = rho[mask].astype(np.float64)
    pick = np.argsort(-target, kind="stable")[: (len(y) + 1) // 2]
    a = np.column_stack([x - x.mean(), y - y.mean(), np.ones(len(x))])
    design = a[pick]
    if np.linalg.matrix_rank(design) < 3:
        return None
    weight = np.ones(len(pick))
    for _ in range(10):
        v = np.sqrt(weight)
        coef = np.linalg.lstsq(v[:, None] * design, target[pick] * v, rcond=None)[0]
        r = target[pick] - design @ coef
        mad = max(1.4826 * np.median(abs(r - np.median(r))), 1.0e-6)
        weight = np.minimum(1.0, 1.345 * mad / np.maximum(abs(r), 1e-12))
    return a @ coef


def blocks(labels, rho, forced, pad):
    """One immutable observation for every decision. Label 0 is unassigned."""
    for oid in np.unique(labels):
        if oid <= 0:
            continue
        num, ids, stats, _ = cv2.connectedComponentsWithStats((labels == oid).astype("uint8"), connectivity=8)
        for idx in range(1, num):
            x, y, w, h, n = map(int, stats[idx])
            info = {
                "id": int(oid),
                "component": idx,
                "area": n,
                "retained": n >= 30,
                "selected": False,
                "forced": False,
                "ratio": None,
            }
            if n < 30:
                yield info, None
                continue
            box = np.s_[max(0, y - pad) : y + h + pad, max(0, x - pad) : x + w + pad]
            mask = ids[box] == idx
            outside = ndimage.distance_transform_edt(~mask)
            ring = (~mask) & (outside <= 6)
            med = float(np.median(rho[box][mask]))
            ratio = med / float(np.median(rho[box][ring])) if ring.any() else None
            passed = ratio is not None and ratio > 1.03
            info.update(
                ratio=ratio,
                selected=passed or int(oid) in forced,
                median=med,
                forced=int(oid) in forced and not passed,
                ring=int(ring.sum()),
            )
            yield info, (box, mask, outside)


def refine(depth, labels, b=3, *, forced=()):
    """D1 visible layer plus sparse D2 behind accepted masks, in input units."""
    if not np.all(np.isfinite(depth) & (depth > 0)) or depth.shape != labels.shape:
        raise ValueError("Expected a positive depth for every sensor pixel")
    rho = 1.0 / depth
    visible = rho.copy()
    rear = np.zeros_like(depth)
    fg = np.zeros_like(depth, bool)
    log, todo = [], []
    for info, geometry in blocks(labels, rho, forced, max(6, 2 * b + 3)):
        log.append(info)
        if info["selected"]:
            box, mask, _ = geometry
            fg[box] |= mask
            todo.append((info, geometry))
    for info, (box, mask, outside) in sorted(todo, key=lambda pair: pair[0]["median"]):
        r = rho[box]
        inside = ndimage.distance_transform_edt(mask) if (~mask).any() else np.full(mask.shape, np.inf)
        core = inside > b
        border = mask & ~core
        info.update(core=int(core.sum()), branch="harmonic" if core.any() else "plane")
        if core.any():
            new = harmonic(r, border, core)
        else:
            new = np.full_like(r, np.nan)
            fit = near_plane(r, mask)
            if fit is not None:
                new[mask] = fit
        good = border & np.isfinite(new) & (new > 0)
        visible[box][good] = new[good]
        anchors = (outside > b) & (outside <= 2 * b + 3) & ~fg[box]
        zone = (outside <= b) & (~fg[box] | mask)
        back = harmonic(r, zone, anchors)
        usable = np.isfinite(back) & (back > 0)
        skirt = usable & ~mask
        visible[box][skirt] = back[skirt]
        rear[box][usable & mask] = 1 / back[usable & mask]
        info.update(
            fallback_front=int((border & ~good).sum()),
            anchors=int(anchors.sum()),
            anchor_depth_px10_50_90=np.quantile(1 / r[anchors], [0.1, 0.5, 0.9]).tolist()
            if anchors.any()
            else [],
            anchored_inside=int((usable & mask).sum()),
            fallback_rear=int((zone & ~usable).sum()),
        )
    z = np.where(visible == rho, depth, 1 / visible)
    return {"depth": z, "rear": rear, "fg": fg}, log
