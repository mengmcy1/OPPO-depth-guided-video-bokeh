"""Front Gaussians that lie on the relief surface and hide what is behind them.

The deployed front sheet uses Gaussians parallel to the sensor with a density of
0.09, so overlapping parts of one subject average instead of occluding. Both
changes here leave the closed-aperture image alone: tilt adds components along
the central ray only, and the footprint bound follows the density.
"""

import math

import torch
from torch.nn import functional as F

from .ff_gap_fill import far_side
from .ff_optical_gs import bounded_sheet, project, pull_views, push_views


def slope(d):
    """Disparity change per pixel. The smaller one-sided difference ignores depth steps."""
    out = []
    for axis in (-1, -2):
        step = d.diff(dim=axis)
        pad = (1, 0, 0, 0) if axis == -1 else (0, 0, 1, 0)
        after = (0, 1, 0, 0) if axis == -1 else (0, 0, 0, 1)
        a, b = F.pad(step[None, None], pad)[0, 0], F.pad(step[None, None], after)[0, 0]
        out.append(torch.where(a * b > 0, torch.where(a.abs() < b.abs(), a, b), torch.zeros_like(a)))
    return torch.stack(out)


def tilted_sheet(d, params, grad):
    """Lay each footprint on the plane through its neighbours' depths."""
    rep = bounded_sheet(d, params, "adaptive")
    xyz, z = rep[0], rep[0][:, 2]
    ray = xyz / z[:, None]
    flat = bounded_sheet(d, params, "tangent")[4]
    t = (0.0001 * z.square()).square()[:, None]
    width = (flat[:, [0, 1], [0, 1]] - ray[:, :2].square() * t).clamp_min(1e-14).sqrt()  # camera units
    # One pixel is z / w wide. A disparity step g moves the point by -z^2 g along its ray.
    along = -z[:, None] * d.shape[1] * width * grad.permute(1, 2, 0).reshape(-1, 2)
    cross = ray[:, :, None] * F.pad(width * along, (0, 1))[:, None, :]
    lift = along.square().sum(1)[:, None, None] * ray[:, :, None] * ray[:, None, :]
    return (*rep[:4], rep[4] + cross + cross.transpose(1, 2) + lift)


def with_density(params, density):
    """Raise the base density from 0.09, keeping the learned per-pixel ratio below 1."""
    out = params.clone()
    level = (0.09 * (0.8 * params[4]).exp()).clamp(max=0.5) * (density / 0.09)
    out[4] = (level.clamp(max=0.97) / 0.09).log() / 0.8
    return out


def with_depth_weight(params, d, beta):
    """The 2D counterpart of occlusion: softmax splatting by disparity."""
    out = params.clone()
    out[4] = params[4] + beta * (d - d.median()).clamp(-1.5, 1.5) / 0.8
    return out


def render(scene, settings, disk, *, shape="flat", density=0.09, tent=False, beta=0.0, back="adaptive", fill=False, chunk=16, parts=False):
    """Two-layer pupil average with separate drawing options for the front and back layers.

    shape is flat, tilt or thin (no axial extent), back is adaptive, tangent (thin) or tent.
    parts returns the premultiplied front RGBA and the backing for every ray instead.
    """
    if scene.blocker is not None or scene.hidden is not None or len(scene.d) != 1:
        raise ValueError("Expected one plain two-layer scene")
    h, w = scene.d.shape[-2:]
    front, rear = scene.d[0]
    params = scene.gs[0].reshape(2, 6, h, w)
    colour = torch.cat([scene.fg, scene.alpha], 1)[0]
    pts = (settings[:, None, 1:] * disk[None]).flatten(0, 1).float()
    focus = settings[:, 0, None].expand(-1, len(disk)).flatten().float()
    near = with_density(params[0], density) if density != 0.09 else params[0]
    if beta:
        near = with_depth_weight(near, front, beta)
    if not tent:
        top = tilted_sheet(front, near, slope(front)) if shape == "tilt" else bounded_sheet(front, near, "tangent" if shape == "thin" else "adaptive")
    source = far_side(scene.bg[0], rear, reach=min(24, 1 + float(settings[:, 1].max()))) if fill else (scene.bg[0], rear)
    floor = None if back == "tent" else bounded_sheet(rear, params[1], back)
    out = []

    def flat_splat(d, tex, v, p, t, holes):
        v = torch.cat([v[:2] * (0.20 / 0.32), v[2:5], v[4:5]], 0)
        return push_views(tex, d, p, t, holes, v, offset_gain=p.norm(dim=1).clamp_max(1.0))

    for i in range(0, len(pts), chunk):
        p, t = pts[i : i + chunk], focus[i : i + chunk]
        holes = [pull_views(tex, d, p, t) for tex, d in ((colour, front), source)]
        f = flat_splat(front, colour, near, p, t, holes[0]) if tent else project(top, colour, p, t, holes[0])
        b = flat_splat(rear, scene.bg[0], params[1], p, t, holes[1]) if back == "tent" else project(floor, scene.bg[0], p, t, holes[1])
        out.append(torch.cat((f[:, :4], b[:, :3]), 1) if parts else f[:, :3] + (1 - f[:, 3:4]) * b)
    if parts:
        return torch.cat(out).reshape(len(settings), len(disk), 7, h, w).split((4, 3), 2)
    return torch.cat(out).reshape(len(settings), len(disk), 3, h, w).mean(1)


def stretch(d, radius):
    """Largest relative footprint change over the aperture, |a . g|."""
    return radius * slope(d).square().sum(0).sqrt() if math.isfinite(radius) else None
