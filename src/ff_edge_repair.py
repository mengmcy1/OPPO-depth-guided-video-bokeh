"""Optional camera-space reassignment of in-focus detail to an observed rear.

The distance, thickness and motion tests use only the predicted clip. The same
edited scene is valid for all lens settings. There is no replacement of final
RGB, no segmentation label and no data-dependent instance identifier.
"""
from dataclasses import replace

import cv2
import numpy as np
import torch

from .ff_alpha import distance
from .ff_defocus import box, smooth
from .ff_disparity import RADIUS as STRENGTH
from .ff_horn_support import thin_proximity

SELECTED = "physical"


def move_to_rear(state, amount):
    """Transfer an equal fraction of foreground area and premultiplied colour.

    F + (1-a)B = (1-w)F + (1-a+wa)B', also in the presence of a nearer layer.
    The bypass for w=0 preserves the original backing behind opaque pixels.
    """
    alpha = (1 - amount) * state.alpha
    fg = (1 - amount) * state.fg
    rear = (1 - state.alpha) * state.bg + amount * state.fg
    bg = torch.where((amount > 0) & (alpha < 1), rear / (1 - alpha).clamp_min(1e-8), state.bg)
    return replace(state, alpha=alpha, fg=fg, bg=bg.clamp(0, 1))


def core_offset(dist):
    """Extra distance to robust foreground beyond a locally flat boundary."""
    noncore = (dist < 5).astype("uint8")
    if noncore.all():
        return np.zeros_like(dist)
    reach = cv2.distanceTransform(noncore, cv2.DIST_L2, 5)
    return reach + np.minimum(dist, 0)


def excursion(masks, index):
    """Normal excursion during half a frame of shutter exposure."""
    earlier, later = max(0, index - 1), min(len(masks) - 1, index + 1)
    if earlier == later:
        return np.zeros(masks[index].shape, dtype="f")
    speed = abs(distance(masks[later]) - distance(masks[earlier])) / (later - earlier)
    return cv2.blur(speed, (5, 5)) * 0.25


def exterior_fields(base, state, masks, guide, anchor, scale, index):
    """Common far-background evidence plus the excess over the initial coverage."""
    target = masks[index]
    dist = distance(target)
    if dist.shape != guide.shape or tuple(state.alpha.shape) != (1, 1, *dist.shape):
        raise ValueError("All tracks, relative depth and surfaces must use the same output grid")

    def field(v):
        return torch.as_tensor(v, device=state.alpha.device, dtype=state.alpha.dtype)[None, None]

    radius = (float(anchor) - field(guide)) * (0.8 * STRENGTH)
    far = smooth((radius - 1) / 3) * smooth((radius / max(float(scale), 1.) - 0.5) / 0.35)
    if state.blocker is not None:
        far = far * (1 - state.blocker[0][None, 3:4])
    # The initial decomposition must have declared the pixel nearly transparent.
    # Never undo a reduction of a spurious foreground from the initial matte.
    extra = (state.alpha - base.alpha).clamp_min(0) / state.alpha.clamp_min(1e-7)
    weak = extra * smooth((0.08 - base.alpha) / 0.06)
    return field, dist, far, weak


def donor_evidence(x, bank):
    """One vote per distinct time; a flow pair from one time cannot corroborate itself."""
    rgb = x[:, None, :3].float()
    photo = (bank[:, :, :3].float() - rgb).abs().mean(2) / 255
    disparity = (bank[:, :, 3].float() - x[:, None, 3].float()).abs() / 255
    vote = smooth((0.10 - photo) / 0.07) * smooth((0.18 - disparity) / 0.12)
    vote = vote * (bank[:, :, 5] > 0)
    times = vote.unflatten(1, (4, 2)).amax(2)
    return times.topk(2, dim=1).values[:, 1:2]


def colour_conflict(base, state, dist):
    """Test the implied *foreground* colour against independently opaque pixels.

    The observation itself can be used to reconstruct a central ray, but it
    cannot also count as independent evidence for a new in-focus surface.
    """
    visible = ((base.alpha >= .95) & (dist > 2)).float()
    sampled = base.fg + (1 - base.alpha) * base.bg
    moments = box(torch.cat([visible, visible * sampled, visible * sampled.square()], 1), 25)
    mass = moments[:, :1]
    mean = moments[:, 1:4] / mass.clamp_min(1e-8)
    spread = (moments[:, 4:] / mass.clamp_min(1e-8) - mean.square()).clamp_min(0).sqrt()
    colour = state.fg / state.alpha.clamp_min(1e-7)
    outlier = ((colour - mean).abs() / (.04 + 2 * spread)).amax(1, keepdim=True)
    return 1 - smooth(mass * 25 * 25 / 8) * (1 - smooth(outlier - .75))


def repair_scene(base, state, masks, guide, anchor, scale, index, mode, *, x=None, bank=None):
    """Candidate interventions, with earlier reference conditions kept independent."""
    field, dist, far, weak = exterior_fields(base, state, masks, guide, anchor, scale, index)
    d = -field(dist)
    if mode in ("separate", "confirmed", "physical", "motion"):
        thin = field(thin_proximity(masks[index], width=9, extended_only=True))
    elif mode in ("core", "travel"):
        thin = smooth((field(core_offset(dist)) - 5.) / 2.25)
    else:
        raise ValueError(mode)
    if mode == "travel":
        d = d - field(excursion(masks, index))
    if mode in ("confirmed", "physical", "motion"):
        if x is None or bank is None:
            raise ValueError("The corrected scene needs the original Query observations")
        support = donor_evidence(x, bank)
        thin = thin * support
        if mode != "confirmed":
            conflict = colour_conflict(base, state, -d)
            weak = weak * torch.maximum(conflict, support)
        if mode == "motion":
            reach = d - field(excursion(masks, index))
            weak = weak * smooth((reach - 1.) / 2)
            thin = thin * smooth(reach / 2)
    # Relabel thin-support errors even if they predate the Query. Elsewhere
    # remove at most the new, unsupported fraction of the front radiance.
    thin = thin * smooth((d - 1.) / 2)
    weak = weak * smooth((d - 2.) / 2)
    return move_to_rear(state, far * torch.maximum(thin, weak))
