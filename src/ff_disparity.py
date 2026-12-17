"""Map normalized disparity control to a positive two-surface camera representation."""

import numpy as np

from .ovg_connected_depth import DIRECTIONS, edge_slices

# Previously fitted plane response, W4/D2, 2026-11-30 dev15. Share this
# calibration without importing the Gaussian pipeline in the ATB worker.
SLOPE = 1.2487796264658388
RADIUS = 16 * SLOPE * 1280 / 1024


def disparity_surfaces(fields, disparity, focus, max_radius, lens_px, mask, subject_radius=0.5):
    """The signed front CoC in pixels is max_radius*(disparity-focus), except on protected pixels.

    Both depths are in an arbitrary, common positive gauge. Retain the learned
    rear/front depth ratio and rear colour. Neither depth is a metric estimate.
    """
    if (
        not np.isfinite([focus, max_radius, lens_px]).all()
        or min(max_radius, lens_px) <= 0
        or not 0 <= focus <= 1
    ):
        raise ValueError("Invalid disparity control")
    q = np.asarray(disparity, dtype=np.float32)
    if (
        q.shape != fields["z"].shape
        or mask.shape != q.shape
        or mask.dtype != bool
        or not np.isfinite(q).all()
        or q.min() < 0
        or q.max() > 1
    ):
        raise ValueError("Expected normalized disparity and mask on the rendered grid")
    delta = (q - focus) * max_radius
    if subject_radius is not None:
        if not np.isfinite(subject_radius) or subject_radius < 0:
            raise ValueError("Invalid subject radius")
        delta[mask] = np.clip(delta[mask], -subject_radius, subject_radius)
    anchor = max_radius * (1.0 + focus)
    rho = (anchor + delta) / lens_px
    front = 1.0 / rho
    back = front * np.maximum(1.0, fields["z2"] / fields["z"])
    tears = fields["tears"].copy()
    for i, d in enumerate(DIRECTIONS):
        a, b = edge_slices(*d)
        tears[i][a] |= (mask[a] != mask[b]) | (np.maximum(rho[a], rho[b]) > 1.03 * np.minimum(rho[a], rho[b]))
    return dict(fields, z=front, z2=back, tears=tears), float(lens_px / anchor)


def background_gain(disparity, focus, masks, native_radius, target_radius):
    """One lens gain for a whole tracked clip, before the f-number adjustment.

    Use the median nominal radius of untracked points behind focus. This
    measures the requested defocus on the input disparity field, not the
    diameter of a measured highlight. Every pixel has equal weight. Computing
    the median on histograms avoids allocating a full video of float radii.
    The 2x upper limit bounds support on clips with almost no depth contrast.
    """
    if (
        disparity.ndim != 3
        or disparity.dtype != np.uint8
        or masks.shape != disparity.shape
        or masks.dtype != bool
        or np.shape(focus) != (len(masks),)
        or not np.isfinite(focus).all()
        or np.any((np.asarray(focus) < 0) | (np.asarray(focus) > 1))
        or not np.isfinite([native_radius, target_radius]).all()
        or min(native_radius, target_radius) <= 0
    ):
        raise ValueError("Expected 8-bit disparity, one mask and focus per frame, and positive radii")
    bins = np.arange(256) / 255.0
    counts, depths = [], []
    for q, f, mask in zip(disparity, focus, masks, strict=True):
        hist = np.bincount(q[~mask], minlength=256)
        valid = (hist > 0) & (bins < f)
        counts.append(hist[valid])
        depths.append(f - bins[valid])
    if not depths or not any(len(v) for v in depths):
        raise ValueError("No untracked pixels behind the focal plane")
    depths = np.concatenate(depths)
    order = np.argsort(depths)
    cumulative = np.cumsum(np.concatenate(counts)[order])
    n = int(cumulative[-1])
    mid = np.searchsorted(cumulative, [(n + 1) // 2, n // 2 + 1])
    native = float(native_radius * depths[order[mid]].mean())
    ratio = float(target_radius / native)
    gain = min(2.0, ratio)
    return {
        "native_px": native,
        "request_px": float(target_radius),
        "applied_px": native * gain,
        "gain": gain,
        "limited": ratio > 2.0,
        "support": n,
        "support_fraction": float(n / disparity.size),
    }


def local_camera(w, h):
    """Square-pixel virtual camera for same-view refocus, with no pose estimation.

    f_px=max(w,h) sets units. The disparity-to-inverse-depth conversion
    compensates that same focal length when projecting the optical radius.
    This camera does not claim metric depth or a physical field of view.
    """
    if min(w, h) < 1:
        raise ValueError("Invalid virtual sensor")
    f = max(w, h)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float32)


def local_layers(image):
    """Neutral initial backing and connectivity before disparity/optical inference."""
    h, w = image.shape[:2]
    z = np.ones((h, w), np.float32)
    return {
        "K": local_camera(w, h),
        "z": z,
        "z2": z,
        "rear": image,
        "tears": np.zeros((len(DIRECTIONS), h, w), bool),
    }
