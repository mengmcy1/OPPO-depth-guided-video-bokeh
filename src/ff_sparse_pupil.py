"""A single compact local Gaussian set, reusable across a bounded pupil.

Projection is shared by color variants. The prediction is indexed in the
source image, not in a four-dimensional voxel grid. The maximum supported
aperture and the sampling probes are fixed once when the cloud is built.
"""

import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from .ff_aperture_visibility import (
    envelope,
    intersections,
    pack,
    projection,
    reduce_hits,
    tents,
)
from .ff_optical_gs import pull_views
from .ff_pupil import prefilter
from .ff_shutter import feasible


def potential(alpha, near, far, maximum, probes):
    """Project the foreground onto hypothetical far points at multiple pupil positions.

    The projection shift relative to the nearer layer is independent of focus.
    Check both occluded source pixels and mixed central observations. Unknown
    areas are outside the observed support, not proof of a true disocclusion.
    """
    if len(probes) == 0 or maximum < 0:
        raise ValueError("Specify a nonempty pupil")
    # For each far point, project to the same ray in the nearer sheet. This
    # uses the local two-plane approximation supplied by the step detector.
    gap = (near - far).clamp_min(0)
    clear = torch.zeros_like(alpha)
    for block in probes.split(8):
        cover = pull_views(alpha[None], gap, block * maximum, block.new_zeros(len(block)))[:, 0]
        clear = torch.maximum(clear, (1.0 - cover).amax(0))
    return clear


def directions(unit):
    t = torch.arange(32, device=unit.device, dtype=unit.dtype) * (2 * math.pi / 32)
    return torch.cat([unit, unit * 0.5, torch.stack([t.cos(), t.sin()], dim=1)], 0)


def spatial_normal(a):
    # Normal from nearer to farther, in sensor coordinates.
    z = F.avg_pool2d(a[None, None], 5, 1, 2, count_include_pad=False)[0, 0]
    y, x = torch.gradient(z)
    g = torch.stack([-x, -y], -1)
    return g / g.norm(dim=-1, keepdim=True).clamp_min(0.02)


@dataclass
class Bank:
    cloud: object
    first: torch.Tensor
    second: torch.Tensor
    near: torch.Tensor
    far: torch.Tensor
    alpha: torch.Tensor
    raw: torch.Tensor
    depth: torch.Tensor
    maximum: float
    probe_count: int
    allocated: int
    opened: int

    def features(self, plate, radius, num, *, filtered=True):
        back, fg = feasible(self.raw, plate, self.alpha[None])
        front = torch.cat((fg, self.alpha[None]), 0)
        if filtered:
            # Filter only the samples retained in this bank. Neither hidden
            # texture nor an extra network pass is needed outside the union.
            def blur(signal, mask, height):
                stack = torch.cat([signal, mask[None].float()], 0) * mask[None]
                decoded = prefilter(stack.permute(1, 2, 0), height, num, 1.35).permute(2, 0, 1)
                return decoded[:-1] / decoded[-1:].clamp_min(1.0e-7)

            front = blur(front, self.first, radius[0])
            back = blur(back, self.second, radius[1])
        a = front[:, self.first].T
        b = back[:, self.second].T
        return torch.cat([a, torch.cat([b, torch.ones_like(b[:, :1])], 1)], 0)


def assemble(near, far, alpha, raw, plate, depth, maximum, probes, *, mode="sweep", extent=None, spawn=None):
    """The first point occupies the dominant surface. Include additional
    physical samples in the reveal band, plus a one-pixel interpolation collar.
    """
    if alpha.ndim != 2 or near.shape != alpha.shape or far.shape != alpha.shape or raw.shape[0] != 3:
        raise ValueError("One camera and one local step expected")
    if extent is None:
        extent = torch.ones_like(alpha, dtype=torch.bool)
    alpha = torch.where(extent, alpha, 0.0)
    alpha = torch.where(alpha < 0.005, 0.0, torch.where(alpha > 0.995, 1.0, alpha))
    # Outside valid steps leave a single observation at its own depth.
    valid = (near - far) > 0.1
    alpha = torch.where(valid, alpha, 0.0)
    far = torch.where(valid & extent, far, depth)
    close = alpha >= 0.5
    physical = alpha > 0
    halo = F.max_pool2d(physical[None, None].float(), 3, 1, 1)[0, 0] > 0
    front = halo
    second = alpha < 1.0
    if mode == "sweep":
        clear = potential(alpha, near, far, maximum, probes)
        openable = F.max_pool2d(clear[None, None], 3, 1, 1)[0, 0] > 0.003
        if spawn is not None:
            openable = openable & spawn
        second = second | openable
    elif mode == "distance":
        front, second = envelope(alpha, near, far, maximum)
    elif mode == "dense":
        front = second = torch.ones_like(close)
    elif mode != "no_hidden":
        raise ValueError(mode)
    # Make the collar zero-opacity, including near the edge of the fitted
    # region. Ensure every physical overlap is strictly depth ordered.
    near = torch.where(front & ~physical, torch.maximum(near, far + 0.15), near)
    assert (front | second).all()
    return from_footprints(near, far, alpha, raw, plate, depth, front, second, maximum, len(probes))


def from_footprints(near, far, alpha, raw, plate, depth, front, second, maximum, probe_count):
    """Rebuild the canonical fixed-shape local cloud without predicting anything."""
    if not (front | second).all() or (front.shape != alpha.shape or second.shape != alpha.shape):
        raise ValueError("Incomplete footprint")
    close = alpha >= 0.5
    back, fg = feasible(raw, plate, alpha[None])
    layers = [
        (near, torch.cat([fg, alpha[None]]), front, ~close, None),
        (far, torch.cat([back, torch.ones_like(alpha[None])]), second, close, None),
    ]
    cloud = pack(layers)
    return Bank(
        cloud,
        front,
        second,
        near,
        far,
        alpha,
        raw,
        depth,
        maximum,
        probe_count,
        int((front & second).sum()),
        int((second & (alpha >= 1.0)).sum()),
    )


def condition(feature, ids, cam, points, normal, reference, coeff):
    """A zero-centered opacity slice. Identity at the principal ray.

    Linear and negative-quadratic terms are a Gaussian query gate relative to
    its value at zero. Keep all fully opaque samples exactly opaque. Limit the
    update to the sum of premultiplied coverage and color, never change RGB
    independently. This low-order ablation is not a replication of dGS.
    """
    a = feature[ids, 3]
    v = (points[cam] * normal[ids]).sum(-1) / reference
    delta = coeff[0] * v - 0.5 * coeff[1].square() * v.square()
    new = (a * delta.clamp(-4.0, 4.0).exp()).clamp_max(1.0)
    return torch.where((a > 0.001) & (a < 0.999), new / a.clamp_min(0.001), torch.ones_like(a))


def compose(
    bank,
    plates,
    disk,
    radius,
    focus,
    *,
    beta=4.0,
    compare=True,
    conditional=None,
    step=0.1,
    filtered=True,
    chunk=8,
    return_rays=False,
):
    if radius < 0 or radius > bank.maximum + 1.0e-5:
        raise ValueError("Lens exceeds the precomputed visibility envelope")
    cloud = bank.cloud
    h, w = bank.depth.shape
    fields = torch.stack((bank.near, bank.far))
    texture = {
        k: bank.features(v, (fields - focus) * radius, len(disk), filtered=filtered)
        for k, v in plates.items()
    }
    source = next(iter(texture))
    cloud = replace(cloud, rgba=texture[source].contiguous())
    if conditional is not None:
        normal = spatial_normal(bank.alpha).reshape(-1, 2)[cloud.ids]
    outputs = {}

    def save(k, x):
        outputs.setdefault(k, []).append(x)

    for raw_points in disk.split(chunk):
        points = raw_points * radius
        hole = pull_views(bank.raw, bank.depth, points, points.new_full((len(points),), focus)).permute(
            0, 2, 3, 1
        )
        _, _, meta = projection(cloud, points, focus)
        hits = intersections(cloud, meta)
        for name, v in texture.items():
            save(name, reduce_hits(hits, cloud.disparity, v, hole, separation=step))
        if conditional is not None:
            rays, ids, _ = hits
            scale = condition(cloud.rgba, ids, rays // (h * w), points, normal, bank.maximum, conditional)
            save(
                "angle",
                reduce_hits(hits, cloud.disparity, cloud.rgba, hole, separation=step, modulation=scale),
            )
        if compare:
            tent = tents(cloud, points, focus)
            save(
                "linear",
                reduce_hits(tent, cloud.disparity, cloud.rgba, hole, within="linear", separation=step),
            )
            save(
                "cover",
                reduce_hits(
                    tent, cloud.disparity, cloud.rgba, hole, within="linear", separation=step, coverage=True
                ),
            )
            # Soft-z uses an unassociated color estimate weighted by
            # coverage. It is not given a cover-to-transmittance operator.
            save(
                "softz",
                reduce_hits(
                    tent, cloud.disparity, cloud.rgba, hole, within="linear", mode="weighted", beta=beta
                ),
            )
    return {k: torch.cat(s) if return_rays else torch.cat(s).mean(0) for k, s in outputs.items()}
