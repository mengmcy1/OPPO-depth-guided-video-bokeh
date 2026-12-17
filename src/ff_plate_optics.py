"""Refocus a learned background behind a shutter-integrated focused foreground.

The optional 3D path projects one camera-facing Gaussian per background
sample. The lookup path assumes a locally planar surface. Both use the
same deterministic pupil, intrinsics and signed axial-defocus convention.
"""

import math

import torch
from torch.nn import functional as F

from .aperture_renderer import linear_to_srgb, srgb_to_linear
from .ff_quadrature import pupil
from .ff_shutter import background_radius, interior_radius, layer_change, layer_mix


def donor_band(trust, radius, K, aperture, focus):
    """Conservatively bound plate samples reaching the active output pixels.

    Assumes the fixed .7px rear footprint and 1% axial sigma of pixel_layer.
    Allow for off-axis projection and the rasterizer's eps2d. Keep the
    dense path for unusual intrinsics. There is no pruning of the input
    to the hole-fill lookup, so its radiance is unaffected by this mask.
    """
    h, w = trust.shape[-2:]
    fx, fy, cx, cy, xy, yx = K[[0, 1, 0, 1, 0, 1], [0, 1, 2, 2, 1, 0]].tolist()
    limit = max(w, h)
    if xy or yx or fx < limit / 16 or fy <= 0 or not (0 <= cx <= w and 0 <= cy <= h):
        return None
    ratio = max(1.0, fy / fx)
    marginal = math.hypot(0.7 * ratio, 0.007 * (1.2 * limit / fx + ratio * float(aperture) / float(focus)))
    # Opacity below 1/255 is discarded; four marginal sigmas plus a pixel
    # of rounding margin are conservative for the supported cameras.
    pad = math.ceil(float(radius.amax()) * ratio + 4 * math.hypot(marginal, math.sqrt(0.0015)) + 1)
    if pad > min(96, h // 2, w // 2):
        return None
    k = 2 * pad + 1
    spread = F.max_pool2d(trust, (1, k), 1, padding=(0, pad))
    return F.max_pool2d(spread, (k, 1), 1, padding=(pad, 0))[0, 0] > 0


def camera_lens(
    bg, radius, samples=96, *, camera=None, foreground=None, active=None, fill=None, scheme="legacy"
):
    if bg.ndim != 4 or radius.shape != bg[:, :1].shape or len(bg) != 1:
        raise ValueError("One RGB layer and one radius map required")
    _, _, h, w = bg.shape
    closed = bg if foreground is None else (bg, torch.zeros_like(bg))
    if samples == 1:
        return closed
    disk = pupil(samples, 1.0, device=bg.device, dtype=bg.dtype, scheme=scheme)
    if camera is not None:
        from .layered_aperture import pixel_layer
        from .ovg_optics import raster

        K, focus, aperture = camera
        if aperture == 0:
            return closed
        rho = 1.0 / float(focus) - radius[0, 0] / (K[0, 0] * float(aperture))
        if not (torch.isfinite(rho) & (rho > 0)).all():
            raise ValueError("Invalid inferred plate depth")
        valid = None
        if active is not None:
            if not (active > 0).any():
                return closed
            valid = donor_band(active, radius, K, aperture, focus)
        surface = pixel_layer(
            bg[0].permute(1, 2, 0),
            rho.reciprocal(),
            K,
            torch.eye(4, device=bg.device, dtype=bg.dtype),
            valid=valid,
            subdivisions=1,
            layer_id=1,
        )
    y, x = torch.meshgrid(torch.arange(h, device=bg.device), torch.arange(w, device=bg.device), indexing="ij")
    pos = torch.stack((x, y), -1) + 0.5
    scale = bg.new_tensor([2 / w, 2 / h])
    total = torch.zeros_like(bg)
    if foreground is not None:
        front_pm, alpha, shift_radius = foreground
        rgba = torch.cat((front_pm, alpha), 1)
        correction = torch.zeros_like(total)
    # An optional **diagnostic** changes only residual-ray fill, never the
    # projected Gaussians. The deployment path retains the original lookup.
    lookup, lookup_r = (bg, radius) if fill is None else fill
    for part in disk.split(12):
        # For a more distant point, rho_back - rho_focus is negative.
        shift = part[:, None, None, :] * lookup_r.permute(0, 2, 3, 1)
        if camera is not None:
            shift[..., 1] *= K[1, 1] / K[0, 0]
        grid = (pos - shift) * scale - 1.0
        gathered = F.grid_sample(
            lookup.expand(len(part), -1, -1, -1), grid, padding_mode="border", align_corners=False
        )
        if camera is not None:
            rays = raster(surface, K, focus, part * aperture, h, w, background=gathered.permute(0, 2, 3, 1))
            gathered = rays.permute(0, 3, 1, 2)
        total += gathered.sum(0, keepdim=True)
        if foreground is not None:
            # The two surfaces use the same pupil point. A nearer foreground
            # and a farther background travel in opposite sensor directions.
            offset = part[:, None, None, :] * shift_radius.permute(0, 2, 3, 1)
            if camera is not None:
                offset[..., 1] *= K[1, 1] / K[0, 0]
            u = (pos + offset) * scale - 1.0
            shifted = F.grid_sample(
                rgba.expand(len(part), -1, -1, -1), u, padding_mode="border", align_corners=False
            )
            delta = shifted - rgba
            correction += (delta[:, :3] - delta[:, 3:] * gathered).sum(0, keepdim=True)
    if foreground is not None:
        return total / samples, torch.where(shift_radius == 0, 0.0, correction / samples)
    return total / samples


def compose_plate(
    net, image, dist, signed, base, *, camera=None, samples=96, inspect=False, prune=False, scheme="legacy"
):
    """Input/output RGB is display encoded. All radiance ops are in linear light."""
    alpha, plate, _ = net(image, dist)
    radius = background_radius(signed, dist)
    trust = layer_mix(signed, dist, radius)
    raw = srgb_to_linear(image)

    def combine(result):
        layer = layer_change(raw, plate, alpha, result)
        value = linear_to_srgb(layer.clamp(0, 1)).clamp(0, 1)
        return torch.lerp(base, value, trust)

    lens = camera_lens(plate, radius, samples, camera=camera, active=trust if prune else None, scheme=scheme)
    result = combine(lens)
    if inspect:
        diagnostic = {"alpha": alpha, "plate": plate, "trust": trust, "plate_radius": radius, "lens": lens}
        if camera is not None:
            diagnostic["lookup"] = combine(camera_lens(plate, radius, samples, scheme=scheme))
        return result, diagnostic
    return result


def joint_lens(
    net,
    image,
    dist,
    signed,
    fallback,
    *,
    camera=None,
    samples=96,
    prune=False,
    rear_field=None,
    discrete=True,
    scheme="legacy",
    filter_plate=False,
):
    """Return the focused-layer control and the additional local-DoF experiment."""
    if samples == 1:
        return fallback, fallback
    alpha, plate, pm = net(image, dist)
    radius = background_radius(signed, dist)
    trust = layer_mix(signed, dist, radius)
    fill = None
    if rear_field is not None:
        from .ff_rear import control

        predicted = rear_field(image, dist, signed, alpha, plate, radius)
        radius, far, hidden, _ = control(predicted, plate, radius, hard=discrete)
        if camera is not None:
            K, focus, aperture = camera
            # Positive inverse depth in the existing virtual camera gauge.
            limit = K[0, 0] * float(aperture) / float(focus) * 0.999
            radius, far = radius.clamp_max(limit), far.clamp_max(limit)
        fill = hidden, far
    foreground = interior_radius(signed, dist, radius)
    emitters = plate
    if filter_plate:
        # Match the finite pupil footprint on this *second* background layer.
        # Keep the unfiltered pinhole estimate in layer_change. Applying the
        # blur there as well would leave input texture on the exposed side.
        from .ff_pupil import prefilter

        emitters = prefilter(plate[0].movedim(0, -1), -radius[0, 0], samples, 1.35)
        emitters = emitters.movedim(-1, 0)[None]
    rear, delta = camera_lens(
        emitters,
        radius,
        samples,
        camera=camera,
        foreground=(pm, alpha, foreground),
        fill=fill,
        scheme=scheme,
        active=trust if prune else None,
    )
    first = layer_change(srgb_to_linear(image), plate, alpha, rear)

    def result(rgb):
        return torch.lerp(fallback, linear_to_srgb(rgb.clamp(0, 1)).clamp(0, 1), trust)

    return result(first), result(first + delta)
