"""Appearance observations for a scene in one frame's coordinate system.

A target that is hidden at time t cannot provide a photometric match.
Estimate a displacement field from visible, farther support. Transfer
this field beneath the silhouette and let the observation network decide
where an aligned surface is present. No labelled region or pose enters here.
"""

import cv2
import numpy as np

# One direct, one locally extended and one globally extended slot per view.
FIELDS = ("r", "g", "b", "q", "prior_q", "cycle", "match", "gap", "motion", "residual")
WIDTH = len(FIELDS)
BRANCHES = 3


def sensor_channels(raw, mask, q):
    """RGB, quantized disparity and signed distance on the target grid."""
    m = mask.astype("uint8")
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    dist = (128 + np.rint(5 * dist)).clip(0, 255).astype("uint8")
    return [raw, q[..., None], dist[..., None]]


def coords(shape):
    y, x = np.mgrid[: shape[0], : shape[1]].astype("f")
    return np.stack([x, y], -1)


def read(a, uv, nearest=False):
    return cv2.remap(
        a, uv, None, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def inside(uv):
    h, w = uv.shape[:2]
    return (uv[..., 0] >= 0) & (uv[..., 0] <= w - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= h - 1)


def norm(v):
    return np.sqrt(np.sum(v * v, axis=-1))


def avg(t, k):
    return cv2.boxFilter(t, -1, (k, k), borderType=cv2.BORDER_REFLECT_101)


def weighted(value, weight, k):
    if value.ndim == 3:
        return avg(value * weight[..., None], k) / np.maximum(avg(weight, k), 1e-9)[..., None]
    return avg(value * weight, k) / np.maximum(avg(weight, k), 1e-9)


def disparity_fit(flow, uv, q, quality):
    """Robust image motion plus a parallax term. A fit, not a pose estimate.

    Normalized x,y and their products approximate rotation even when the
    local anchor has no support. A disparity term describes relative motion.
    The fit is low rank and its inliers are selected without reference labels.
    """
    h, w = q.shape

    def design(pos, d):
        x = pos[..., 0] / (w * 0.5) - 1
        y = pos[..., 1] / (h * 0.5) - 1
        return np.stack([np.ones_like(x), x, y, x * x, y * y, x * y, d, x * d, y * d], -1)

    step = max(3, min(h, w) // 92)
    s = np.s_[step // 2 :: step, step // 2 :: step]
    x = design(uv[s], q[s]).reshape(-1, 9).astype("d")
    y = flow[s].reshape(-1, 2).astype("d")
    ref = quality[s].ravel().astype("d")
    p = ref.copy()
    for _ in range(4):
        wx = x.T * p[None]
        ridge = np.array([0.001, 0.01, 0.01, 0.04, 0.04, 0.04, 0.08, 0.16, 0.16]) * max(
            0.01, ref.sum() / 1000
        )
        theta = np.linalg.solve(wx @ x + np.diag(ridge), wx @ y)
        e = np.linalg.norm(y - x @ theta, axis=-1)
        scale = max(0.25, float(np.median(e[ref > 0.05]))) if np.any(ref > 0.05) else 1.0
        p = ref / (1.0 + (e / (2 * scale)) ** 2)
    # Compute the two smoothly varying fields on a coarse grid.
    points = uv[::4, ::4]
    xy = coords(points.shape)
    xy[..., 0] = (xy[..., 0] + 0.5) * w / points.shape[1] - 0.5
    xy[..., 1] = (xy[..., 1] + 0.5) * h / points.shape[0] - 0.5
    base = design(xy, np.zeros(xy.shape[:2], "f"))
    m = np.stack([base[..., :6] @ theta[:6], base[..., :3] @ theta[6:]], 2)
    m = cv2.resize(m.reshape(*xy.shape[:2], 4).astype("f"), (w, h), interpolation=cv2.INTER_LINEAR)
    return m[:, :, :2], m[:, :, 2:]


def background_plane(uv, q, mask, forward, quality, fallback):
    """An optional single-plane motion hypothesis from visible background flow.

    Use the farther half of reliable, non-subject matches. Keep the ordinary
    motion model if the fit is ambiguous, ill-conditioned or extrapolates
    unreasonably at a corner. Neither calibration nor ground truth is used.
    """
    h, w = q.shape
    sample = np.s_[2::5, 2::5]
    keep = (quality[sample] >= 0.35) & ~mask[sample].astype(bool)
    if keep.sum() < 96:
        return fallback
    keep &= q[sample] <= np.median(q[sample][keep])
    start = uv[sample][keep]
    end = start + forward[sample][keep]
    matrix, inlier = cv2.findHomography(start, end, cv2.RANSAC, 1.0, maxIters=1000, confidence=0.995)
    if matrix is None or not np.isfinite(matrix).all() or inlier.sum() < max(48, len(start) * 0.30):
        return fallback
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], "f")
    denom = corners @ matrix[2, :2] + matrix[2, 2]
    if denom.min() < 0.4 or denom.max() > 2.5:
        return fallback
    target = cv2.perspectiveTransform(corners[None], matrix)[0]
    if not cv2.isContourConvex(target) or cv2.contourArea(target, oriented=True) <= 0:
        return fallback
    if np.max(norm(target - corners)) > max(w, h) * 0.5:
        return fallback
    return cv2.perspectiveTransform(uv, matrix) - uv


def _xy_length(v):
    return np.sqrt(v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1])


def view(
    x,
    q,
    mask,
    rgb,
    other_q,
    motion,
    *,
    donor_mask=None,
    return_positions=False,
    plane=False,
    backing_only=False,
):
    """Return a [H,W,3,10] byte array and optionally the actual sample positions.

    Only channel 5=0 marks an absent slot. Diagnostic XY coordinates use the
    same zero-based pixel centres as cv2.remap, before border handling.
    backing_only omits the direct slot from the returned array and retains
    both extended hypotheses in the same order as the usual [:,:,1:].
    """
    h, w = q.shape
    uv = coords(q.shape)
    magnitude = _xy_length if backing_only else norm
    forward, backward = motion.astype("f", copy=not backing_only)
    direct = uv + forward
    valid = inside(direct)
    rev = read(backward, direct)
    cycle = magnitude(forward + rev)
    photo = cv2.absdiff(x, read(rgb, direct)).mean(-1, dtype="f")
    quality = np.where(valid, 1.0 / (1 + cycle * cycle) / (1 + photo / 12), 0).astype("f")
    weights = (quality + 1.0e-4) * np.exp(-8 * q) * np.where(mask, 0.07, 1.0).astype("f")
    # Propagate a far prior without consuming any ground-truth geometry.
    far = weighted(q, weights, 45)
    far = np.minimum(q, far)
    f0, f1 = disparity_fit(forward, uv, q, quality)
    # Motion not explained by the global fit is extended locally only.
    residual = (forward - f0 - f1 * q[:, :, None]).clip(-80, 80)
    local = weighted(residual, weights, 45)
    local_q = f0 + f1 * far[:, :, None] + local
    global_q = f0 + f1 * far[:, :, None]

    # A second lookup allows the source surface disparity to adjust rotation
    # plus parallax. Damp it to avoid snapping a background back to foreground.
    def refine(f):
        cand = read(other_q, uv + f)
        d = np.minimum(cand - far, 0.06)
        return f + np.clip(f1 * d[:, :, None], -3, 3) * 0.7

    local_q = refine(local_q)
    global_q = refine(global_q)
    if plane:
        global_q = background_plane(uv, q, mask, forward, quality, global_q)
    flows = (local_q, global_q) if backing_only else (forward, local_q, global_q)
    out = np.empty((h, w, len(flows), WIDTH), "uint8")
    positions = []
    for i, flow in enumerate(flows):
        target = uv + flow
        if return_positions:
            positions.append(target)
        samples = read(rgb, target)
        depth = read(other_q, target)
        good = inside(target)
        occ = magnitude(flow + read(backward, target))
        delta = magnitude(flow - forward)
        mismatch = magnitude(flow - f0 - f1 * depth[..., None])
        if donor_mask is not None and (backing_only or i > 0):
            good &= read(donor_mask.astype("uint8"), target, True) == 0
        out[:, :, i, :3] = samples
        out[:, :, i, 3] = np.rint(depth * 255)
        out[:, :, i, 4] = np.rint(far * 255)
        out[:, :, i, 5] = np.where(good, np.maximum(1, np.rint(255 / (1 + occ))), 0)
        out[:, :, i, 6] = np.rint(255 * quality)
        out[:, :, i, 7] = np.rint(255 / (1 + np.abs(depth - far) * 12))
        out[:, :, i, 8] = np.rint(255 * delta / (delta + 4))
        out[:, :, i, 9] = np.rint(255 / (1 + mismatch))
    return (out, np.stack(positions, axis=2)) if return_positions else out
