"""One learned, pinhole-consistent foreground and backing for a focus pull.

The subject is a thin surface at the tracked distance. With a new focus
only the virtual camera changes. Measured background disparity may vary
spatially. All radiances and premultiplied colors are in linear light.
"""

import math
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from .aperture_renderer import linear_to_srgb, srgb_to_linear
from .ff_defocus import box, smooth
from .ff_disparity import local_camera
from .ff_pupil import prefilter
from .ff_quadrature import pupil
from .ff_shutter import background_radius, feasible


def background_plane(q, focus, masks):
    """Median of observed farther untracked pixels in a clip of byte disparities."""
    if (
        q.ndim != 3
        or q.dtype != np.uint8
        or masks.dtype != bool
        or q.shape != masks.shape
        or focus.shape != (len(q),)
    ):
        raise ValueError("Incompatible track and controls")
    if not (np.isfinite(focus) & (focus >= 0) & (focus <= 1)).all():
        raise ValueError("Invalid subject disparity")
    counts = np.zeros(256, dtype=np.int64)
    for image, track, f in zip(q, masks, focus, strict=True):
        n = int(math.ceil(f * 255))
        counts[:n] += np.bincount(image[~track], minlength=256)[:n]
    total = int(counts.sum())
    if total == 0:
        raise ValueError("No observed background behind the focus")
    indexes = np.searchsorted(counts.cumsum(), [(total + 1) // 2, total // 2 + 1])
    return float(indexes.mean() / 255.0), total


def pull_curve(focus, target, start, end):
    """1-based frame endpoints. A descending interval plays the focus change in reverse."""
    if not 0 <= target <= 1 or focus.ndim != 1 or not (np.isfinite(focus) & (focus >= 0) & (focus <= 1)).all():
        raise ValueError("Invalid normalized disparity")
    if min(start, end) < 1 or max(start, end) > len(focus) or start == end:
        raise ValueError("Use two distinct 1-based frame numbers within the video")
    t = np.clip((np.arange(1, len(focus) + 1) - start) / (end - start), 0.0, 1.0)
    weight = t * t * (3.0 - 2.0 * t)
    # Restrict this lens move to the farther side of the tracked plane.
    return focus - weight * np.maximum(focus - target, 0), weight


def reframe(q, anchor, masks, far, radius, strength, *, planes=False):
    """Put both endpoints a user-specified blur radius apart, in a positive gauge.

    The normalized byte range is symmetric around half disparity to retain
    headroom for content beyond either endpoint. The keyframes remain the
    same irrespective of a change to the output f-number.
    """
    if not 0 < radius <= strength < float("inf") or not 0 <= far <= 1:
        raise ValueError("Radius must lie within the selected lens range")
    if (
        q.ndim != 3
        or q.shape != masks.shape
        or masks.dtype != bool
        or q.dtype != np.uint8
        or anchor.shape != (len(q),)
    ):
        raise ValueError("Expected corresponding disparity frames and selected objects")
    if not np.isfinite(anchor).all() or np.any((anchor < 0) | (anchor > 1)):
        raise ValueError("Invalid initial subject disparity")
    span = radius / strength
    dest = (1 - span) * 0.5
    first = 1 - dest
    intervals = anchor - far
    ok = intervals >= 1 / 255
    if not planes and not ok.any():
        raise ValueError("Subject and background disparities are indistinguishable")
    # Never divide by a vanishing or reversed gap. Interpolate the *input*
    # anchors over such frames under the same policy as a missing mask.
    if not planes and not ok.all():
        intervals = np.interp(np.arange(len(q)), np.flatnonzero(ok), intervals[ok])
    new = np.empty_like(q)
    for i, frame in enumerate(q):
        if planes:
            values = np.where(masks[i], first, dest)
        else:
            values = dest + (frame.astype("f") / 255.0 - far) * (span / intervals[i])
        new[i] = np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)
    return new, np.full(len(q), first), dest


class Blocker(NamedTuple):
    rgba: torch.Tensor
    lead: torch.Tensor  # radius in front of the subject, at f/1.4


class Exposure(NamedTuple):
    foreground: torch.Tensor  # premultiplied RGB and coverage, HWC
    backing: torch.Tensor  # linear, HWC
    gap: torch.Tensor  # signed separation (pixels at f/1.4), HW
    anchor: float  # normalized tracked disparity
    strength: float
    blocker: Blocker | None = None


def split_image(net, raw, dist, signed, anchor, strength, *, hard=False, extend=True):
    """Predict once at the original focus. No destination focus enters the decomposition."""
    if not 0 <= anchor <= 1 or not 0 < strength < float("inf"):
        raise ValueError("Invalid tracked geometry")
    linear = srgb_to_linear(raw)
    if hard:
        alpha = (dist > 0).float()
        plate = linear
    else:
        alpha, plate, _ = net(raw, dist)
    gap = background_radius(signed, dist).clamp_max(anchor * strength)
    if extend:
        good = ((alpha < 0.05) & (dist < -3) & (signed < 0)).float()
        data = torch.cat([linear, -signed, torch.ones_like(good)], 1) * good

        # At opacity near one the decomposed backing is undetermined.
        # Estimate that color and depth only from unoccluded samples.
        def average(size, fallback):
            sums = box(data, size)
            ratio = sums[:, :4] / sums[:, 4:5].clamp_min(1e-6)
            return torch.lerp(fallback, ratio, smooth(sums[:, 4:5] / 0.08))

        inferred = average(25, average(49, average(97, torch.cat([plate, gap], 1))))
        plate = torch.lerp(plate, inferred[:, :3], smooth((alpha - 0.9) * 10))
        gap = torch.lerp(gap, inferred[:, 3:4], smooth((dist + 4) / 6))
    # An untouched exterior pixel retains its measured depth, including
    # surfaces nearer than the track. This is not a third-layer estimator.
    gap = torch.lerp(gap, -signed, smooth((-dist - 4) / 8))
    gap = gap.clamp((anchor - 1) * strength, anchor * strength)
    plate, front = feasible(linear, plate, alpha)
    rgba = torch.cat((front, alpha), 1)
    return Exposure(
        rgba[0].permute(1, 2, 0).contiguous(),
        plate[0].permute(1, 2, 0).contiguous(),
        gap[0, 0].contiguous(),
        float(anchor),
        float(strength),
    )


def observation(scene):
    result = over(scene.foreground, scene.backing)
    return over(scene.blocker.rgba, result) if scene.blocker is not None else result


def over(front, back):
    return front[..., :3] + (1 - front[..., 3:]) * back


def grid(h, w, like):
    y, x = torch.meshgrid(
        torch.arange(h, device=like.device), torch.arange(w, device=like.device), indexing="ij"
    )
    return torch.stack((x, y), -1).to(like.dtype) + 0.5


def look(texture, pos, radius, points):
    h, w, _ = texture.shape
    xy = pos + points[:, None, None] * radius[..., None]
    uv = xy * texture.new_tensor([2 / w, 2 / h]) - 1
    return F.grid_sample(
        texture.permute(2, 0, 1)[None].expand(len(points), -1, -1, -1),
        uv,
        align_corners=False,
        padding_mode="border",
    ).permute(0, 2, 3, 1)


RASTER_EPS = 0.0015  # Pixel variance added by ovg_optics.raster.


def basis(mode):
    """Nominal Gaussian width and opacity with constant integral per source pixel."""
    if mode == "initial":
        return 0.35, 0.09
    if mode != "moment":
        raise ValueError(f"Unknown footprint {mode!r}")
    # Two square pixels contribute variance 1/12 each per axis.
    variance = 1.0 / 6.0 - RASTER_EPS
    return math.sqrt(variance), 0.09 * 0.35**2 / variance


def surface(texture, k, depth, *, footprint="initial"):
    from .layered_aperture import pixel_layer

    sigma, opacity = basis(footprint)
    return pixel_layer(
        texture, depth, k, torch.eye(4, device=k.device), subdivisions=1, sigma_pixels=sigma, opacity=opacity
    )


def project(layer, k, position, offsets, h, w, hole):
    from .ovg_optics import raster

    color, a = raster(layer, k, position, offsets, h, w, return_alpha=True)
    # The optically thin basis interpolates each sheet. Physical transparency
    # is its learned fourth channel, composited once, not the kernel density.
    return torch.where(a[..., None] > 0, color / a[..., None].clamp_min(1e-8), hole)


def transport(
    scene, target, *, samples=32, stop=1.4, scheme="split", methods=("forward",), footprint="initial"
):
    if not 0 <= target <= scene.anchor or not stop >= 1 or samples < 2:
        raise ValueError("Expected a farther focus plane and an open lens or infinity")
    if not methods or not set(methods) <= {"forward", "pull", "independent"}:
        raise ValueError("Unknown projection method")
    if math.isinf(stop):
        return dict.fromkeys(methods, observation(scene))
    h, w = scene.gap.shape
    lens = max(w, h) * 0.025 / 1.4
    source = scene.strength * (1 + scene.anchor)
    target_inv = scene.strength * (1 + target)
    step = (source - target_inv) * 1.4 / stop
    rear_radius = step - scene.gap * (1.4 / stop)
    front_radius = torch.full_like(scene.gap, step)
    front = prefilter(scene.foreground, front_radius, samples, 1.35)
    rear = prefilter(scene.backing, rear_radius, samples, 1.35)
    blocker = scene.blocker
    if blocker is not None:
        if "independent" in methods:
            raise ValueError("Independent-layer diagnostic expects two surfaces")
        top_radius = step + blocker.lead * (1.4 / stop)
        top = prefilter(blocker.rgba, top_radius, samples, 1.35)
    points = pupil(samples, 1.0, device=front.device, dtype=front.dtype, scheme=scheme)
    if "forward" in methods:
        k = front.new_tensor(local_camera(w, h))
        zf = torch.full_like(scene.gap, lens / source)
        zb = lens / (source - scene.gap)
        layer_a = surface(front, k, zf, footprint=footprint)
        layer_b = surface(rear, k, zb, footprint=footprint)
        if blocker is not None:
            layer_c = surface(top, k, lens / (source + blocker.lead), footprint=footprint)
    results = {name: torch.zeros_like(scene.backing) for name in methods}
    if "independent" in results:
        opacity = torch.zeros_like(scene.gap)
        bottom = torch.zeros_like(scene.backing)
    xy = grid(h, w, front)
    for batch in points.split(8):
        a = look(front, xy, front_radius, batch)
        b = look(rear, xy, rear_radius, batch)
        if blocker is not None:
            c = look(top, xy, top_radius, batch)
        if "pull" in results:
            view = over(a, b)
            if blocker is not None:
                view = over(c, view)
            results["pull"] += view.sum(0)
        if "independent" in results:
            results["independent"] += a[..., :3].sum(0)
            opacity += a[..., 3].sum(0)
            bottom += b.sum(0)
        if "forward" in results:
            offsets = batch * (0.025 / stop)
            fa = project(layer_a, k, lens / target_inv, offsets, h, w, a)
            ba = project(layer_b, k, lens / target_inv, offsets, h, w, b)
            view = over(fa, ba)
            if blocker is not None:
                ca = project(layer_c, k, lens / target_inv, offsets, h, w, c)
                view = over(ca, view)
            results["forward"] += view.sum(0)
    if "independent" in results:
        results["independent"] += (1 - opacity[..., None] / samples) * bottom
    return {key: (v / samples).clamp(0, 1) for key, v in results.items()}


def display(linear):
    return linear_to_srgb(linear.clamp(0, 1)).clamp(0, 1)
