"""Use RGB saliency only to resolve conflicting first-frame prompts.

The usual overlap and missing-frame tests remain the first decision. The
vote cannot override explicit user input, and never uses evaluation masks,
focus commands, rendered images, names or prior-specific thresholds.
"""

import cv2
import numpy as np

from .ff_semantic_seed import consistent_support, object_cue


def relative_motion(first, second, one, many, *, require_both=True):
    """Foreground flow relative to a camera fit on neither of the masks."""
    from .ff_step_history import previous_map

    h, w = first.shape
    if second.shape != first.shape or one.shape != first.shape or many.shape != first.shape:
        raise ValueError("Need aligned gray images and support")
    uv, valid = previous_map(first, second)
    bg = valid & ~(one | many)
    if bg.sum() < 1024:
        return None
    yy, xx = np.indices((h, w), dtype=np.float32)
    xy = np.stack([xx, yy], -1)
    # A bounded sample count and a deterministic classic RANSAC fit.
    y, x = np.where(bg[::4, ::4])
    if len(x) < 64:
        return None
    mat, inliers = cv2.estimateAffinePartial2D(
        xy[4 * y, 4 * x], uv[4 * y, 4 * x], method=cv2.RANSAC, ransacReprojThreshold=1.5
    )
    if mat is None or not np.isfinite(mat).all() or inliers.mean() < 0.5:
        return None
    error = np.linalg.norm(uv - cv2.transform(xy, mat), axis=2)
    row = {"background": float(np.median(error[bg]))}
    for key, q in (("single", one), ("multiple", many)):
        ok = valid & q
        if ok.sum() < 32 or ok.sum() < 0.25 * q.sum():
            if key == "multiple" or require_both:
                return None
            row[key] = None
        else:
            row[key] = float(np.median(error[ok]))
    return row


def confirm_movement(rgb, single, expanded, decision, *, veto=False):
    """Veto an RGB-driven switch in the absence of independent movement.

    The alternate veto rule only trusts evidence *against* the expansion.
    Unresolved motion does not count as evidence in either direction.
    """
    result = dict(decision, flow=[], appearance=decision["use_expanded"])
    if decision["previous"] or not decision["use_expanded"]:
        return result
    size = (1024, 576) if rgb.shape[2] >= rgb.shape[1] else (576, 1024)

    def gray(j):
        return cv2.cvtColor(cv2.resize(rgb[j], size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)

    def track(x):
        return cv2.resize(x.astype("uint8"), size, interpolation=cv2.INTER_NEAREST_EXACT) > 0

    count = 0
    for j in range(0, len(rgb) - 4, 4):
        info = relative_motion(
            gray(j), gray(j + 4), track(single[j]), track(expanded[j]), require_both=not veto
        )
        result["flow"].append(info)
        if info is not None:
            moving = info["multiple"] > info["background"] + 1.0
            if moving != veto:
                count += 1
    majority = count * 2 > len(result["flow"])
    result["use_expanded"] = not majority if veto else majority
    if veto:
        result["reason"] = "veto" if majority else "appearance"
    else:
        result["reason"] = "confirmed" if result["use_expanded"] else "unconfirmed"
    return result


def associated_part(rgb, single, multiple, decision):
    """Test a smaller complementary region for repeated contact and co-motion.

    The old mask cannot replace or modify the newly chosen subject. Only
    consider adding a small interacting item. Observer-independent temporal
    evidence is measured in pixels at the final sensor resolution.
    """
    from .ff_step_history import previous_map

    info = dict(contact=False, co_motion=False, checked=0, touching=0, matching=0)
    if decision["previous"] or not decision["use_expanded"]:
        return info
    if single.shape != multiple.shape or single.dtype != np.bool_ or multiple.dtype != np.bool_:
        raise ValueError("Two registered Boolean tracks required")
    if single.sum() > multiple.sum() or not single.any():
        return info
    n = len(rgb)
    size = (1024, 576) if rgb.shape[2] >= rgb.shape[1] else (576, 1024)

    def mask(z):
        return cv2.resize(z.astype("uint8"), size, interpolation=cv2.INTER_NEAREST_EXACT) > 0

    def gray(j):
        return cv2.cvtColor(cv2.resize(rgb[j], size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    prev = None
    yy, xx = np.indices(size[::-1], dtype=np.float32)
    xy = np.stack((xx, yy), axis=2)
    for j in range(n - 1):
        a = mask(single[j])
        b = mask(multiple[j])
        side = (a & ~b) & (cv2.dilate(b.astype("uint8"), kernel) > 0)
        other = (b & ~a) & (cv2.dilate(a.astype("uint8"), kernel) > 0)
        if min(side.sum(), other.sum()) < 12:
            prev = None
            continue
        info["touching"] += 1
        next_frame = gray(j + 1)
        uv, valid = previous_map(gray(j) if prev is None else prev, next_frame)
        prev = next_frame
        flow = uv - xy
        if min((side & valid).sum(), (other & valid).sum()) < 12:
            continue
        info["checked"] += 1
        velocities = [np.median(flow[region & valid], axis=0) for region in (side, other)]
        info["matching"] += int(np.linalg.norm(velocities[0] - velocities[1]) <= 1.5)
    info["contact"] = info["touching"] * 2 > n - 1
    info["co_motion"] = info["matching"] * 2 > n - 1
    return info


def support_dice(cue, mask):
    """Continuous, common-grid overlap. Do not simply prefer the larger mask."""
    if cue.ndim != 2 or not np.isfinite(cue).all() or mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("Need a finite saliency image and one binary proposal")
    a, b = np.quantile(cue, [0.50, 0.95])
    saliency = ((cue - a) / max(1.0e-7, b - a)).clip(0, 1)
    projected = cv2.resize(mask.astype("f"), cue.shape[::-1], interpolation=cv2.INTER_AREA)
    denom = float(saliency.sum() + projected.sum())
    return float(2.0 * (projected * saliency).sum() / max(denom, 1.0e-7))


def vote(rgb, single, multiple, missing_a, missing_b, encoder):
    """One clip-wide vote at the start, middle and end. Ties keep the old rule."""
    if len(rgb) != len(single) or len(single) < 3:
        raise ValueError("At least three registered frames are needed")
    old = consistent_support(single, multiple, missing_a, missing_b)
    result = dict(**old, previous=old["use_expanded"], votes=[], reason="unchanged")
    if old["use_expanded"] or len(missing_b) > len(missing_a) or not multiple.any():
        return result
    net = encoder()
    for j in (0, (len(single) - 1) // 2, len(single) - 1):
        if j in missing_b or j in missing_a:
            continue
        cue = object_cue(net, rgb[j])
        p, q = [support_dice(cue, v[j]) for v in (single, multiple)]
        result["votes"].append(dict(frame=j + 1, single=p, multiple=q))
    result["use_expanded"] = sum(r["multiple"] > r["single"] for r in result["votes"]) >= 2
    result["reason"] = "vote" if result["use_expanded"] else "single"
    return result


def spans_frame(masks):
    """A video-wide background cue for two conflicting proposals only."""
    if masks.ndim != 3 or masks.dtype != np.bool_:
        raise ValueError("Boolean track required")
    across = (masks[:, :, 0].mean(1) > 0.5) & (masks[:, :, -1].mean(1) > 0.5)
    vertical = (masks[:, 0, :].mean(1) > 0.5) & (masks[:, -1, :].mean(1) > 0.5)
    return bool((across | vertical).mean() > 0.5)


def resolve(rgb, single, expanded, missing_a, missing_b, encoder, *, roi=None):
    """Arbitrate only conflicting automatic tracks. User prompts bypass this path."""
    if single.shape != expanded.shape or single.shape != rgb.shape[:3]:
        raise ValueError("Registered frame sequence and masks required")
    data = rgb
    s, m = single, expanded
    if roi is not None:
        x, y, w, h = roi
        if min(x, y) < 0 or min(w, h) < 1 or x + w > rgb.shape[2] or y + h > rgb.shape[1]:
            raise ValueError("Invalid sensor region")
        data = rgb[:, y : y + h, x : x + w]
        s, m = [u[:, y : y + h, x : x + w] for u in (single, expanded)]
    first = vote(data, s, m, missing_a, missing_b, encoder)
    selected = confirm_movement(data, s, m, first, veto=True)
    selected["before_border"] = selected["use_expanded"]
    if (
        not selected["previous"]
        and selected["use_expanded"]
        and spans_frame(m)
        and not spans_frame(s)
        and s.any()
    ):
        selected.update(reason="border", use_expanded=False)
    parts = associated_part(data, s, m, selected)
    selected.update(parts=parts)
    if not selected["use_expanded"]:
        return single, missing_a, selected
    if parts["co_motion"]:
        # Keep the primary track's loss report; filled frames are still estimates.
        return single | expanded, missing_b, selected
    return expanded, missing_b, selected
