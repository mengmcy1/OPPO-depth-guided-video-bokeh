"""Optional positive-point SAM2 track and robust subject-depth correction."""

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage

from src.mask_layers import harmonic


def _track_union(logits, ids, count):
    """One visible support for one shared focus, even when masks overlap."""
    if (
        count < 1
        or logits.ndim != 4
        or logits.shape[:2] != (count, 1)
        or len(ids) != count
        or set(ids) != set(range(1, count + 1))
    ):
        raise ValueError("Unexpected object ids or SAM2 mask dimensions")
    return (logits[:, 0] > 0).any(dim=0).cpu().numpy()


@torch.inference_mode()
def subject_track(
    folder, clip, point, weights, tmp, source=None, shape=None, *, selection=None, additional=(), primary=None
):
    """Return the union track. Optionally collect the first object's visible mask for focusing."""
    # Prefer an installed package. This project also keeps optional SAM
    # dependencies outside the main rendering environment.
    bundle = Path(__file__).resolve().parents[2] / "ext-sam2-20261216"
    if importlib.util.find_spec("sam2") is None and (bundle / "sam2/sam2").is_dir():
        sys.path.extend((str(bundle / "sam2"), str(bundle / "deps")))
    from sam2.build_sam import build_sam2_video_predictor

    a, b, w, h = clip["roi"]
    if source is not None:
        a, b = 0, 0
        w, h = shape
    targets = [(point, selection), *additional]
    net = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_l.yaml", str(weights), device="cuda", apply_postprocessing=False
    )
    masks = {}
    tmp.mkdir()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(clip["count"]):
            if source is not None:
                raw = next(source, None)
                if raw is None:
                    raise ValueError("Source clip ends before tracking is complete")
                im = cv2.resize(raw[0], shape, interpolation=cv2.INTER_AREA)[:, :, ::-1]
            else:
                im = np.load(folder / "inputs" / f"{i:06}.npy")
            if not cv2.imwrite(
                str(Path(tmp) / f"{i:06}.jpg"), im[b : b + h, a : a + w, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 98]
            ):
                raise OSError(f"Cannot create tracking source frame {i}")
        state = net.init_state(str(tmp), offload_video_to_cpu=True)
        for obj_id, (target, selector) in enumerate(targets, start=1):
            xy = np.array([[target[0] * (w - 1), target[1] * (h - 1)]], np.float32)
            hook = net.sam_mask_decoder.register_forward_hook(selector) if selector is not None else None
            try:
                net.add_new_points_or_box(
                    state, frame_idx=0, obj_id=obj_id, points=xy, labels=np.ones(1, np.int32)
                )
            finally:
                if hook is not None:
                    hook.remove()
        for i, ids, logits in net.propagate_in_video(state):
            mask = np.zeros(im.shape[:2], bool)
            mask[b : b + h, a : a + w] = _track_union(logits, ids, len(targets))
            masks[i] = mask
            if primary is not None:
                first = np.zeros_like(mask)
                first[b : b + h, a : a + w] = (logits[list(ids).index(1), 0] > 0).cpu().numpy()
                primary[i] = first
        del state, net
    return masks


def stabilize(fields, mask, subject_coc=None):
    """Reject extreme depth outliers only inside the tracked subject."""
    z = fields["z"]
    interior = ndimage.distance_transform_edt(mask) > 3
    if interior.sum() < 32:
        return fields, None, 0
    rho = 1 / z
    mid = np.median(rho[interior])
    mad = np.median(np.abs(rho[interior] - mid))
    limit = max(4 * 1.4826 * mad, 0.12 * mid)
    good = mask & (np.abs(rho - mid) <= limit)
    bad = mask & ~good
    if good.sum() < 0.5 * mask.sum():
        return fields, None, 0
    cleaned = z.copy()
    if bad.any():
        fill = harmonic(rho, bad, good)
        cleaned[bad] = 1 / np.where(np.isfinite(fill[bad]) & (fill[bad] > 0), fill[bad], mid)
    if subject_coc is not None:
        # User-controlled compression of the subject's depth extent. Use a
        # fixed 50mm f/1.4 reference so geometry is independent of refocusing.
        span = subject_coc / (fields["K"][0, 0] * 0.025 / 1.4)
        cleaned[mask] = 1 / np.clip(1 / cleaned[mask], mid - span, mid + span)
    tears = fields["tears"].copy()
    from src.ovg_connected_depth import DIRECTIONS, edge_slices

    for i, d in enumerate(DIRECTIONS):
        a, b = edge_slices(*d)
        tears[i][a] |= mask[a] != mask[b]
    return (
        dict(fields, z=cleaned, z2=np.maximum(cleaned, fields["z2"]), tears=tears),
        float(1 / mid),
        int((cleaned != z).sum()),
    )


def extend_background(fields, mask, rgb, subject, *, radius_px=None):
    """Propagate only farther exterior evidence around a tracked surface.

    The strip spans at most one projected subject-to-infinity separation at
    the nominal 50 mm f/1.4 pupil. Scene layers stay independent of refocus.
    The visible RGB never changes here. Newly exposed backing colours are
    local estimates, not verified observations from another camera.
    """
    if subject is None or not mask.any() or mask.all():
        return fields, 0
    radius = max(1, int(np.ceil(fields["K"][0, 0] * 0.025 / 1.4 / subject)))
    if radius_px is not None:
        radius = max(1, int(radius_px))
    radius = min(radius, max(mask.shape) // 8)
    exterior = cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 5)
    interior = cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, 5)
    z = fields["z"]
    clean = exterior > radius
    deeper = clean & (z > 1.03 * subject)

    def smooth(x):
        return cv2.GaussianBlur(x, (0, 0), radius, borderType=cv2.BORDER_REPLICATE)

    weight = deeper.astype("f")
    mass = smooth(weight)
    total = smooth(clean.astype("f"))
    supported = (mass > 0.01) & (mass > 0.5 * total)
    estimate = np.divide(mass, smooth(weight / z).clip(min=1.0e-8))
    # The exterior silhouette may include a dilated copy of the near depth.
    # Change geometry only where the current sample is closer than the donor.
    outside = (exterior > 0) & (exterior <= radius) & supported
    fix = outside & (z < estimate)
    front = np.where(fix, estimate, z)
    inside = mask & (interior <= radius) & supported & (estimate > 1.03 * front)
    rear = np.maximum(fields["z2"], front)
    rear[inside] = estimate[inside]
    colors = fields["rear"].copy()
    propagated = smooth(weight[:, :, None] * rgb) / mass.clip(min=1.0e-8)[:, :, None]
    colors[inside] = propagated[inside]
    colors[fix] = rgb[fix]
    return dict(fields, z=front, z2=rear, rear=colors), int(fix.sum() + inside.sum())
