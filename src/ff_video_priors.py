"""RGB-only controls. Avoid estimating a lens request from the identity of a video."""

import cv2
import numpy as np


def quantize(disp):
    lo, hi = disp.min(), disp.max()
    if hi <= lo or not np.isfinite(disp).all():
        raise ValueError("Invalid disparity range")
    return ((disp - lo) / (hi - lo) * 255).astype(np.uint8)


def click(q):
    h, w = q.shape
    y, x = np.mgrid[:h, :w].astype("f")
    # Keep floor and frame borders from monopolizing the prompt.
    center = np.exp(-(((y / h - 0.44) / 0.37) ** 2 + ((x / w - 0.5) / 0.45) ** 2))
    rel = q.astype("f") - cv2.GaussianBlur(q.astype("f"), (0, 0), 0.12 * w)
    smooth = cv2.GaussianBlur(q.astype("f"), (0, 0), 2)
    weight = (smooth + 0.5 * rel.clip(0)) * center
    row, col = np.unravel_index(weight.argmax(), weight.shape)
    return int(col), int(row)


def focus_curve(q, masks):
    if q.shape != masks.shape or q.dtype != np.uint8 or masks.dtype != bool:
        raise ValueError("A common uint8 disparity sequence and Boolean track are required")
    if not masks.any((1, 2)).all():
        raise ValueError("No foreground support")
    return np.array([round(float(d[m].mean() / 255), 5) for d, m in zip(q, masks, strict=True)])


def fuse(vda, dp, mode):
    """Keep one per-clip gauge. Match pooled quantiles rather than per-frame statistics."""
    if vda.shape != dp.shape or vda.dtype != np.uint8 or dp.dtype != vda.dtype:
        raise ValueError("Video windows differ")
    if mode == "vda":
        return vda
    if mode == "dp":
        return dp

    def limits(d):
        s = np.bincount(d.ravel(), minlength=256).cumsum()
        return np.searchsorted(s, [s[-1] * 0.05, s[-1] * 0.95]).astype(float)

    u, v = limits(vda)
    lo, hi = limits(dp)
    scale = (v - u) / (hi - lo) if hi - lo > 0 and v > u else 1

    def frame(a, b):
        a = a.astype("f")
        calibrated = np.clip((b.astype("f") - lo) * scale + u, 0, 255)
        if mode == "aligned":
            out = calibrated
        elif mode == "mix":
            out = 0.5 * (a + calibrated)
        elif mode == "detail":
            # Leave slow VDA variations alone. Borrow just the sharp DP2 transitions.
            diff = calibrated - a
            out = a + diff - cv2.GaussianBlur(diff, (0, 0), 2.5 * a.shape[1] / 720)
        else:
            raise ValueError(mode)
        return np.rint(out).clip(0, 255).astype("uint8")

    return np.stack([frame(a, b) for a, b in zip(vda, dp, strict=True)])


def revisit(masks, flows, *, strict=False):
    """Conservative offline recheck of the first track with two later views.

    Flow shape [2,2,H,W,2] gives target-to-source and return maps, in pixels.
    Only change where both future silhouettes agree and correspondences close.
    """
    from .ff_query_observations import coords, inside, norm, read

    if len(masks) < 3 or masks.dtype != np.bool_ or flows.shape != (2, 2, *masks.shape[-2:], 2):
        raise ValueError("Two neighbouring observations required")
    uv = coords(masks.shape[1:])
    out = masks.copy()
    votes = []
    reliable = []
    for mask, (f, b) in zip(masks[1:3], flows.astype("f"), strict=True):
        xy = uv + f
        votes.append(read(mask.astype("f"), xy))
        reliable.append(inside(xy) & (norm(f + read(b, xy)) < (1.0 if strict else 2.0)))
    hit = np.minimum(*votes) > 0.80
    miss = np.maximum(*votes) < 0.20
    good = np.logical_and.reduce(reliable)
    if strict:
        add = good & hit & ~masks[0]
        remove = good & miss & masks[0]
    else:
        add = good & hit & ~masks[0]
        remove = np.zeros_like(masks[0])
    result = (masks[0] | add) & ~remove
    if not result.any():
        return out
    out[0] = result
    return out


def motion_seed(frames, depth, focus, *, raw=False):
    """Rank first-frame points using relative motion and the supplied focus.

    All measurements come from BGR frames, byte disparity and the requested
    focus. No segmentation annotations or segmentation network are needed.
    The output is a pixel in the first original frame. With raw=True return
    only a motion map in [0,1] and do not use any given focus.
    """
    from .ff_query_observations import coords, disparity_fit, inside, norm, read

    if len(frames) < 7 or len(frames) != len(depth) or (not raw and len(frames) != len(focus)):
        raise ValueError("Expected seven or more aligned frames and focal positions")
    h, w = frames[0].shape[:2]
    if depth[0].shape != (h, w) or depth[0].dtype != np.uint8:
        raise ValueError("Expected an 8-bit disparity map on the image sensor")
    size = (512, max(8, round(512 * h / w)))

    def sample(i):
        v = cv2.resize(cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
        z = cv2.resize(depth[i].astype("f") / 255, size, interpolation=cv2.INTER_AREA)
        return v, z

    origin, q = sample(0)
    uv = coords(q.shape)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    agreement = []
    for j in [1, 3, 6]:
        nxt, z = sample(j)
        f = dis.calc(origin, nxt, None)
        b = dis.calc(nxt, origin, None)
        xy = uv + f
        back = norm(f + read(b, xy))
        photo = cv2.absdiff(origin, read(nxt, xy)).astype("f")
        trust = inside(xy) / (1 + (back / 1.5) ** 2) / (1 + (photo / 28.0) ** 2)
        m0, m1 = disparity_fit(f, uv, q, trust)
        delta = f - (m0 + m1 * q[..., None])
        residual = norm(delta)
        ok = trust > 0.25
        floor = max(0.7, float(np.quantile(residual[ok], 0.60))) if ok.any() else 0.7
        # Suppress background motion and motion discontinuities where
        # an independent object has no consistent spatial support.
        model_error = norm(cv2.GaussianBlur(delta, (0, 0), 4.0))
        outlier = model_error**2 / (model_error**2 + (2.5 * floor) ** 2)
        target = 1.0 if raw else np.exp(-0.5 * ((read(z, xy) - focus[j]) / 0.075) ** 2)
        weighted = outlier * trust * target
        agreement.append(cv2.GaussianBlur(weighted, (0, 0), 4.0))
    stable = np.median(agreement, 0)
    if raw:
        return stable
    rel = (uv - np.array([size[0] / 2, size[1] / 2], "f")) / np.array(size, "f")
    center = np.exp(-2.4 * (rel**2).sum(-1))
    sharp = np.exp(-0.5 * ((q - focus[0]) / 0.065) ** 2)
    merit = center * (0.35 * sharp + 0.65 * cv2.GaussianBlur(sharp, (0, 0), 6.0)) * (0.025 + stable)
    y, x = np.unravel_index(np.argmax(merit), q.shape)
    pt = [int((x + 0.5) * w / size[0]), int((y + 0.5) * h / size[1])]
    return pt, {
        "score": float(merit[y, x]),
        "motion": float(stable[y, x]),
        "focus_error": float(q[y, x] - focus[0]),
    }


def relative_scale(a, b):
    """Match the same sensor rays over all frames actually seen in both passes."""
    if a.shape != b.shape or a.size == 0:
        raise ValueError("Corresponding overlap required")
    keep = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    if not keep.any():
        raise ValueError("No finite positive common predictions")
    ratio = a[keep].astype("f") / b[keep].astype("f")
    if not np.isfinite(ratio).all():
        raise ValueError("Overflow in inverse-depth ratio")
    low, factor, high = np.quantile(ratio, [0.10, 0.5, 0.9])
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Invalid scale")
    return {"count": len(ratio), "ratio": float(factor), "p10": float(low), "p90": float(high)}


def focus_cost(profile, mask, anchor, strength):
    """Mean absolute input defocus at the requested sharp subject in 720p pixels.

    Exclude the ±4 contour used for reporting boundaries. This is a heuristic:
    a subject that legitimately spans several depths is not a single plane.
    """
    if profile.dtype != np.uint8 or mask.dtype != bool or profile.shape != mask.shape:
        raise ValueError("Expected byte disparity and the predicted per-frame silhouette")
    n = 0
    error = 0.0
    kernel = np.ones((9, 9), "uint8")
    for q, m, f in zip(profile, mask, anchor, strict=True):
        area = cv2.erode(m.astype("uint8"), kernel) > 0
        hist = np.bincount(q[area], minlength=256)
        n += int(hist.sum())
        error += np.dot(hist, abs(strength * (np.arange(256) / 255.0 - f)))
    if not n:
        return None
    return float(error / n)


def choose_prior(costs):
    """Choose once per video, with conservative VDA fallback when support is missing."""
    large, vda = costs["dpL"], costs["vda"]
    return {
        "primary": "dpL" if large is not None and large <= 1.0 else "vda",
        "secondary": "dpL" if large is not None and (vda is None or large < vda) else "vda",
    }


def lens_profile(q, masks):
    """Calibrate the tracked and far planes on the 1280-wide control grid."""
    from .ff_disparity import RADIUS
    from .ff_rack import background_plane, reframe

    focus = focus_curve(q, masks)
    far, _ = background_plane(q, focus, masks)
    return reframe(q, focus, masks, far, 8.0, RADIUS)


def dp_lens_candidate(q, masks):
    """Score one DP2-L clip only when the optional VDA fallback was requested."""
    from .ff_disparity import RADIUS

    try:
        profile, near, end = lens_profile(q, masks)
        cost = focus_cost(profile, masks, near, RADIUS)
    except ValueError as error:
        if str(error) not in (
            "No observed background behind the focus",
            "Subject and background disparities are indistinguishable",
        ):
            raise
        return None, None
    return (profile, near, end), cost


def focus_pull(near, end, *, sweep=None, hold=None):
    """Return focus disparity and normalized pull position for each frame."""
    from .ff_rack import pull_curve

    n = len(near)
    first, last = sweep or (max(1, n // 5), n + 1 - max(1, n // 5))
    focus, amount = pull_curve(near, end, first, last)
    if hold:
        amount.fill(float(hold == "far"))
        focus = near + amount * (end - near)
    return focus, amount
