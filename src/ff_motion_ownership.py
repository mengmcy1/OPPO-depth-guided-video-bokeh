"""Return background that the tracked mask swallowed.

A pixel at the silhouette belongs to the surface it moves with. Follow the
subject's motion into other frames and look for the pixel there, then follow the
scenery's. Sunglasses of a bystander next to an elbow are found in the scenery
and not on the arm, whatever the mask says. Colour alone cannot tell, because
the scenery often contains skin, cloth or hair.
"""

from dataclasses import replace

import numpy as np
import torch
from torch.nn import functional as F

from .aperture_renderer import srgb_to_linear
from .ff_background_match import colour_distance, credible
from .ff_optical_gs import display
from .ff_relief import _box
from .ff_shutter import feasible


def subject_flow(flow, inside, sizes=(15, 41, 121)):
    """Motion of the solid subject, continued over its outline. flow is K x 2 x H x W."""
    out, known = torch.zeros_like(flow), torch.zeros_like(flow[:, :1])
    for size in sizes:
        s = _box(torch.cat((flow * inside, inside.expand(len(flow), -1, -1, -1)), 1), size)
        here = (s[:, 2:] > 0.03).float() * (1 - known)
        out, known = out + here * s[:, :2] / s[:, 2:].clamp_min(1e-4), known + here
    return out, known


def follow(images, masks, flow, known):
    """Neighbour pictures seen along the subject's motion. RGB in bytes, availability in channel 5."""
    k, _, h, w = flow.shape
    y, x = torch.meshgrid(torch.arange(h, device=flow.device), torch.arange(w, device=flow.device), indexing="ij")
    grid = torch.stack(((x + flow[:, 0]) * 2 / (w - 1) - 1, (y + flow[:, 1]) * 2 / (h - 1) - 1), -1)
    colour = F.grid_sample(images.float(), grid, align_corners=True)
    seen = F.grid_sample(masks.float(), grid, align_corners=True) > 0.5
    return torch.cat((colour, torch.zeros_like(colour[:, :2]), (seen & (known > 0)).float() * 255), 1)[None]


def outside_range(shown, where, size):
    """How far a colour lies outside the colours of the selected pixels nearby."""
    empty = torch.full_like(shown, -9.0)
    high = F.max_pool2d(torch.where(where, shown, empty), size, 1, size // 2)
    low = -F.max_pool2d(torch.where(where, -shown, empty), size, 1, size // 2)
    return torch.maximum(shown - high, low - shown).amax(1, keepdim=True).clamp(0, 1)


def evidence(shown, bank, distance, images, masks, flow):
    """Colour distance to the scenery, to the moving subject, and to subject colours nearby."""
    solid = ((distance > 4).float())
    moved = follow(images, masks, *subject_flow(flow, solid))
    # The bank holds two backgrounds per neighbour frame. Two frames have to agree.
    each = torch.cat([colour_distance(shown, bank[:, i : i + 2], shift=2) for i in range(0, bank.shape[1], 2)], 1)
    scenery = _box(each.clamp(max=1).topk(2, 1, largest=False).values[:, 1:], 3)
    subject = colour_distance(shown, moved, shift=3).clamp(max=1)
    return scenery, subject, outside_range(shown, distance > 6, 31)


def measured_backing(shown, bank, visible, size=15):
    """One background per pixel, from the frames that agree with what is visible around it."""
    colour, valid = bank[:, :, :3].float() / 255, (bank[:, :, 5:6].float() > 0).float()
    use = (visible[:, None].float() * valid)[0]
    miss = _box(torch.cat(((colour - shown[:, None]).abs().mean(2, keepdim=True)[0] * use, use), 1), size)
    weight = torch.exp(-(miss[:, :1] / miss[:, 1:].clamp_min(1e-4)).clamp(max=1) / 0.02) * (miss[:, 1:] > 0.02) * valid[0]
    total = weight.sum(0, keepdim=True)
    return (weight * colour[0]).sum(0, keepdim=True) / total.clamp_min(1e-9), total > 1e-6


def behind(signed, distance, size=25):
    """How much farther the scenery next to the outline is than the subject there, in blur pixels."""
    beside, inside = (distance < -1).to(signed), (distance > 3).to(signed)
    s = _box(torch.cat((beside, beside * signed, inside, inside * signed), 1), size)
    return s[:, 3:] / s[:, 2:3].clamp_min(1e-4) - s[:, 1:2] / s[:, :1].clamp_min(1e-4)


def give_back(scene, distance, bank, images, masks, flow, signed, *, near=0.03, far=0.1, depth=1.0, contrast=0.2, ring=5):
    """Clear solid opacity inside the mask where only the scenery explains the pixel.

    Soft edges are left alone: a mixed pixel matches neither side, and trimming it
    would sharpen motion blur. signed is the depth offset from focus in blur
    pixels, nearer is larger. Returns the scene and the changed pixels.
    """
    raw = scene.fg + (1 - scene.alpha) * scene.bg
    shown = display(raw)
    keep = credible(shown, bank, distance).to(bank.dtype)
    bank = torch.cat((bank[:, :, :5], bank[:, :, 5:6] * keep, bank[:, :, 6:]), 2)
    scenery, subject, palette = evidence(shown, bank, distance, images, masks, flow)
    alien = torch.minimum(subject, palette)
    # Never on a thin part such as a horn, which is all outline and may share the
    # scenery's colour. A mistake there costs more than a swallowed speck.
    thick = F.max_pool2d(distance, 25, 1, 12) > 8
    seed = thick & (scenery < near) & (alien > far) & (scene.alpha > 0.8) & (distance >= depth)
    # Ordinary scenery showing in a corner of the outline blends with what is next
    # to it. Worth an edit only if it looks like neither side, and not for a speck.
    seed = seed & (outside_range(shown, distance < -2, 21) > 0.02)
    seed = seed & (F.avg_pool2d(seed.float(), 5, 1, 2) * 25 > 2.5)
    # What shows beside it has to lie behind the subject. A flag on an obstacle in
    # front moves with the scenery too, and stays where it is.
    seed = seed & (behind(signed, distance) > 2)
    if not seed.any():
        return scene, seed
    # The rest of the same object, up to the outline.
    more = (scenery < 1.5 * near) & ((alien > 0.4 * far) | (thick & (distance < 3))) & (scene.alpha > 0.1)
    for _ in range(4):
        seed = (F.max_pool2d(seed.float(), 3, 1, 1) > 0) & (more | seed)
    backing, known = measured_backing(shown, bank, (distance < -1) | seed)
    deep = (distance > 5).to(raw)
    s = _box(torch.cat((shown * deep, deep), 1), 21)
    front = s[:, :3] / s[:, 3:].clamp_min(1e-4)
    area = (F.max_pool2d(seed.float(), ring, 1, ring // 2) > 0) & known & (s[:, 3:] > 0.01)
    # Mixed pixels next to the object are solved between the two colours, if these
    # differ and the moving subject does not explain them. Shading on an arm does.
    apart = ((front - backing).abs().amax(1, keepdim=True) > contrast) & (alien > 0.3 * far)
    area = known & (seed | (area & apart))
    b, f = srgb_to_linear(backing.clamp(0, 1)), srgb_to_linear(front.clamp(0, 1))
    line = f - b
    solved = (((raw - b) * line).sum(1, keepdim=True) / line.square().sum(1, keepdim=True).clamp_min(1e-5)).clamp(0, 1)
    alpha = torch.where(area, torch.minimum(scene.alpha, torch.where(seed, torch.zeros_like(solved), solved)), scene.alpha)
    edit = alpha < scene.alpha - 1e-3
    bg, fg = feasible(raw, b, alpha)
    return replace(scene, alpha=torch.where(edit, alpha, scene.alpha), bg=torch.where(edit, bg, scene.bg),
                   fg=torch.where(edit, fg, scene.fg)), edit


def neighbours(rgb, masks, ids, flow, device="cuda"):
    """Pictures, masks and motion of the frames a target frame was compared with."""
    ids = list(ids)
    images = torch.as_tensor(np.stack([rgb[k] for k in ids]), device=device).permute(0, 3, 1, 2)
    solid = torch.as_tensor(np.stack([masks[k] for k in ids]).astype("uint8"), device=device)[:, None]
    forward = torch.as_tensor(np.stack([np.asarray(f[0]) for f in flow]), device=device).float()
    return images, solid, forward if forward.shape[1] == 2 else forward.permute(0, 3, 1, 2)
