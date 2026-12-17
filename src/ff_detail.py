"""Lift two camera-aligned depth surfaces to the original image sampling grid."""

import cv2
import numpy as np
import torch

from .aperture_renderer import srgb_to_linear
from .ovg_connected_depth import DIRECTIONS, edge_slices


def output_shape(roi, long_side):
    if long_side < max(roi[2:]) or long_side % 2:
        raise ValueError("Render size must be even and at least the prediction long side")
    return tuple(max(2, 2 * round(i * long_side / (2 * max(roi[2:])))) for i in roi[2:])


def crop_scale_intrinsics(k, roi, shape):
    a, b, w, h = roi
    tw, th = shape
    high = k.copy()
    high[:2, 2] -= np.array([a, b], dtype=k.dtype)
    high[:2] *= np.array([tw / w, th / h], dtype=k.dtype)[:, None]
    return high


def window_intrinsics(predicted, native_shape, canvas_shape, *, fx=None):
    """One stable intrinsic matrix per window, in *canvas* pixels.

    DA3 returns cameras on its own processed depth grid. The stored depth
    and RGB have already been resized to the full padded model canvas.
    Both K and the ray code use pixel edges as origin (centres at i+.5).
    An explicit focal-length override already refers to the canvas.
    """
    h, w = canvas_shape
    n = len(predicted)
    if h <= 0 or w <= 0 or n < 1:
        raise ValueError("Empty camera grid or sequence")
    if fx is not None:
        k = np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]], np.float32)
    else:
        if native_shape is None or len(native_shape) != 2 or min(native_shape) <= 0:
            raise ValueError("Expected original DA3 depth grid (height, width)")
        if np.shape(predicted) != (n, 3, 3) or not np.isfinite(predicted).all():
            raise ValueError("Invalid DA3 camera predictions")
        nh, nw = native_shape
        k = crop_scale_intrinsics(np.median(predicted, axis=0).astype(np.float32), (0, 0, nw, nh), (w, h))
    if not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("Invalid camera prediction")
    return np.repeat(k[None], n, axis=0)


def lift_tears(tear, roi, shape, rho):
    """Retain the low-resolution edge decision across a cell transition."""
    a, b, w, h = roi
    tw, th = shape
    xs = a + np.floor((np.arange(tw) + 0.5) * w / tw).astype(int)
    ys = b + np.floor((np.arange(th) + 0.5) * h / th).astype(int)
    result = np.zeros((4, th, tw), bool)
    for n, (dy, dx) in enumerate(DIRECTIONS):
        left, right = edge_slices(dy, dx)
        y, x = ys[left[0]][:, None], xs[left[1]][None, :]
        yy, xx = ys[right[0]][:, None], xs[right[1]][None, :]
        d = yy - y
        e = xx - x
        edge = result[n][left]
        edge |= (d == 0) & (e == 1) & tear[0, y, x]
        edge |= (d == 0) & (e == -1) & tear[0, y, xx]
        edge |= (d == 1) & (e == 0) & tear[1, y, x]
        if dy and dx:
            edge |= (d == 1) & (e == dx) & tear[n, y, x]
        # A colour-guided correction can place a jump inside an original sensor cell.
        edge |= np.maximum(rho[left], rho[right]) > 1.03 * np.minimum(rho[left], rho[right])
    return result


def lift(raw_bgr, small_rgb, fields, roi, shape, device="cuda"):
    """RGB-guided interpolation with identical positive weights on inverse depths.

    Incoming K is calibrated on the padded prediction canvas. The focus and
    distances remain in the original metric gauge. Source colours come from
    the video before the neural input resize, not from upsampled bokeh.
    """
    a, b, w, h = roi
    tw, th = shape
    if max(raw_bgr.shape[:2]) < max(shape):
        raise ValueError("Requested detail exceeds the supplied source resolution")
    image = cv2.resize(raw_bgr, shape, interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
    ref = torch.as_tensor(image, device=device, dtype=torch.float32) / 255.0
    rgb = srgb_to_linear(ref)

    def crop(v):
        return torch.as_tensor(v[b : b + h, a : a + w], device=device)

    raw = crop(small_rgb)
    low = torch.cat(
        (
            raw,
            crop(fields["rear"]),
            crop(fields["z"]).reciprocal()[..., None],
            crop(fields["z2"]).reciprocal()[..., None],
            crop(fields["prob"])[..., None],
        ),
        -1,
    )
    y = (torch.arange(th, device=device) + 0.5) * h / th - 0.5
    x = (torch.arange(tw, device=device) + 0.5) * w / tw - 0.5
    weighted = torch.zeros((th, tw, 9), device=device)
    mass = torch.zeros((th, tw, 1), device=device)
    # Bilinear support, attenuated across colour disagreement, with finite floor.
    for sy in (0, 1):
        for sx in (0, 1):
            yy = y.floor().long() + sy
            xx = x.floor().long() + sx
            values = low[yy.clamp(0, h - 1)[:, None], xx.clamp(0, w - 1)[None, :]]
            spatial = (1.0 - (yy - y).abs())[:, None] * (1.0 - (xx - x).abs())[None, :]
            contrast = (values[:, :, :3].sqrt() - rgb.sqrt()).square().mean(-1)
            weight = (spatial * (0.001 + torch.exp(-contrast / (2 * 0.08**2))))[..., None]
            weighted += weight * values
            mass += weight
    v = weighted / mass.clamp_min(1.0e-8)
    rho = v[..., 6].cpu().numpy()
    prob = v[..., 8:].clamp(0, 1)
    # Preserve high frequencies only where the rear is observed as the input surface.
    rear = (v[..., 3:6] + (rgb - v[..., :3]) * (1.0 - prob)).clamp(0, 1)
    updated = {
        "K": crop_scale_intrinsics(fields["K"], roi, shape),
        "z": 1.0 / rho,
        "z2": v[..., 7].reciprocal().cpu().numpy(),
        "prob": prob[..., 0].cpu().numpy(),
        "rear": rear.cpu().numpy(),
        "tears": lift_tears(fields["tears"], roi, shape, rho),
    }
    return rgb.cpu().numpy(), updated
