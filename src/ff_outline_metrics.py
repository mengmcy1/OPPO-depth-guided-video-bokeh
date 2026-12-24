"""Diagnostics for ghosts along a silhouette, without a reference image.

Walking from the scenery into the subject, colour moves from one side's to the
other's. If a result turns back on the way and the input does not, it shows a
second outline. Hair, spokes and gaps turn back in the input as well and do not
count. A frame-wide average hardly sees a ghost that is three pixels wide.
"""

import torch
from torch.nn import functional as F

from .ff_relief import _box

REACH = 10


def normals(distance):
    """Unit direction into the subject, a distance without the jump at the outline, and its slope."""
    level = distance - 0.5 * distance.sign()
    soft = F.avg_pool2d(F.pad(level, (2, 2, 2, 2), mode="replicate"), 5, 1)
    soft = F.pad(soft, (1, 1, 1, 1), mode="replicate")
    gx = (soft[..., 1:-1, 2:] - soft[..., 1:-1, :-2]) / 2
    gy = (soft[..., 2:, 1:-1] - soft[..., :-2, 1:-1]) / 2
    size = (gx.square() + gy.square()).sqrt()
    return torch.cat((gx, gy), 1) / size.clamp_min(1e-4), level, size


def profiles(values, direction, where, reach=REACH):
    """Sample N x C x (2 reach + 1) along the normal through every selected pixel."""
    h, w = values.shape[-2:]
    y, x = torch.nonzero(where[0, 0], as_tuple=True)
    step = torch.arange(-reach, reach + 1, device=values.device, dtype=values.dtype)
    n = direction[0, :, y, x]
    px = (x[:, None] + n[0, :, None] * step).clamp(0, w - 1) * 2 / max(1, w - 1) - 1
    py = (y[:, None] + n[1, :, None] * step).clamp(0, h - 1) * 2 / max(1, h - 1) - 1
    out = F.grid_sample(values, torch.stack((px, py), -1)[None], mode="bilinear", align_corners=True)
    return out[0].permute(1, 0, 2), (y, x)


def fall(line):
    """Largest drop of a profile on its way inwards."""
    return (line.cummax(-1).values - line).amax(-1)


def outlines(image, distance, *, contrast=0.12):
    """Rim pixels with one clear outline, and how to read a value's position between the two sides."""
    direction, level, size = normals(distance)
    rim = (level.abs() < 1) & (size > 0.5)
    front = _box(torch.cat((image * (distance > 6), (distance > 6).to(image)), 1), 31)
    back = _box(torch.cat((image * (distance < -6), (distance < -6).to(image)), 1), 31)
    known = (front[:, 3:] > 0.02) & (back[:, 3:] > 0.02)
    front, back = front[:, :3] / front[:, 3:].clamp_min(1e-5), back[:, :3] / back[:, 3:].clamp_min(1e-5)
    axis = front - back
    rim = rim & known & (axis.square().sum(1, keepdim=True).sqrt() > contrast)
    if not rim.any():
        return None
    depth, (y, x) = profiles(level, direction, rim)
    step = torch.arange(-REACH, REACH + 1, device=image.device)
    single = ((depth[:, 0] - depth[:, 0, REACH : REACH + 1] - step).abs() < 2.5).all(-1)
    side, line = back[0, :, y, x].T[..., None], axis[0, :, y, x].T[..., None]

    def place(values):
        p = profiles(values, direction, rim)[0]
        return ((p - side) * line).sum(1) / line.square().sum(1)

    return dict(rim=rim, single=single, place=place, along=lambda v: profiles(v, direction, rim)[0][:, 0])


def second_outline(result, image, distance, *, least=0.1, share=0.5):
    """Share of single outlines where the result turns back and the input does not. Also their number."""
    o = outlines(image, distance)
    if o is None or not o["single"].any():
        return 0.0, 0
    before, after = fall(o["place"](image)), fall(o["place"](result))
    bad = (after > least) & (before < share * after) & o["single"]
    return float(bad.sum() / o["single"].sum()), int(o["single"].sum())


def flicker(previous, current, image_before, image_now, flow, distance, *, band=8):
    """Change along the outline after following the motion, beyond the change of the input.

    flow maps pixels of the current frame into the previous one, 1 x 2 x H x W.
    """
    h, w = current.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=flow.device), torch.arange(w, device=flow.device), indexing="ij")
    grid = torch.stack(((x + flow[:, 0]) * 2 / (w - 1) - 1, (y + flow[:, 1]) * 2 / (h - 1) - 1), -1)
    warp = lambda v: F.grid_sample(v, grid, align_corners=True)
    inside = (grid.abs() <= 1).all(-1)[:, None]
    change = (warp(previous) - current).abs().mean(1, keepdim=True)
    source = (warp(image_before) - image_now).abs().mean(1, keepdim=True)
    zone = inside & (distance.abs() < band) & (source < 0.06)
    return float((change - source).clamp_min(0)[zone].mean()) if zone.any() else 0.0


def hardened(result, image, distance, *, least=0.15, ratio=1.5):
    """Share of single outlines that are steeper in the result than in the input.

    Defocus may soften the scenery next to a sharp subject, but no lens makes a
    rim steeper that motion has softened. A high share means that soft fur or a
    moving limb was cut out with a hard edge. Also their number.
    """
    o = outlines(image, distance)
    if o is None or not o["single"].any():
        return 0.0, 0
    steepest = lambda v: (v[:, 2:] - v[:, :-2]).amax(-1)
    before, after = steepest(o["place"](image)), steepest(o["place"](result))
    bad = (after > least) & (after > ratio * before) & o["single"]
    return float(bad.sum() / o["single"].sum()), int(o["single"].sum())
