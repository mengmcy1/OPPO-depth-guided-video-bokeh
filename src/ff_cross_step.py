"""Optional two-surface support for discontinuities straddling a subject.

Reconstruct once in a fixed aperture gauge. Front and back occupy opposite
sides of the tracked subject even when the subject itself is absent at the
pixel. Only blend in regions not claimed by existing scene layers. Neither a
new focus request nor a change of lens radius modifies eligibility.
"""

from dataclasses import replace

import cv2
import numpy as np
import torch

from .ff_aperture_motion import patch
from .ff_defocus import smooth
from .ff_step_inference import StepRenderer, composite, refine_support
from .ff_step_layers import coherent, extend, propose


def along_edge(prop):
    """Share image verification only within a connected, supported step.

    A reliable contiguous segment must exist nearby. Decay with screen
    distance in units of the local near-to-far displacement. Different
    foreground or background plateaus are not allowed to extend support.
    """

    def image(t):
        return t[0, 0].detach().cpu().numpy()

    edge = image(prop.edge)
    anchors = coherent(edge & (image(prop.learned) > 0.75))
    if not anchors.any():
        return prop.learned
    _, label = cv2.connectedComponents(edge.astype("uint8"))
    dist, nearest = extend(anchors)
    _, indices = extend(edge)
    valid = (label == label.ravel()[nearest]) & edge
    width = np.maximum(1.0, image(prop.jump))
    mismatch = np.zeros_like(width)
    for z in (image(prop.near), image(prop.far)):
        mismatch = np.maximum(mismatch, np.abs(z - z.ravel()[nearest]))

    def taper(x):
        v = np.clip(x, 0.0, 1.0)
        return v * v * (3.0 - 2.0 * v)

    weight = valid * taper(2.0 - dist / width) * taper(2.0 - mismatch / (0.15 * width + 1.0))
    bridge = torch.as_tensor(weight.ravel()[indices], device=prop.support.device)[None, None]
    return torch.maximum(bridge, prop.learned)


def block_weight(patch, shape, device):
    out = torch.zeros(shape, device=device)
    if patch is not None:
        out[patch.roi] = patch.active
    return out


def detect(rgb, guide, anchor, mask, scene, models, unit, strength, *, local=None, previous_patch=None):
    """Return a single proposed crossing in the untracked portion of the image."""
    device = scene.alpha.device
    height = (torch.as_tensor(guide, device=device) - float(anchor))[None, None] * strength
    x = torch.as_tensor(rgb, device=device).permute(2, 0, 1)[None].float() / 255.0
    exclusion = torch.as_tensor(mask, device=device)[None, None] | (scene.alpha > 0.01)
    if scene.blocker is not None:
        exclusion |= scene.blocker[0][None, 3:4] > 0.01
    if local is not None:
        for sheet in (local.front, local.blocker, local.middle):
            if sheet is not None:
                exclusion |= sheet.texture[None, 3:4] > 0.01
    # Both halves must exist. A necessary condition avoids running the
    # heads in clips with no substantial nearer region.
    if not ((height > 2.0) & ~exclusion).any() or not ((height < -2.0) & ~exclusion).any():
        return None, height
    prop = propose(x, height, exclusion, unit, models[0], verifier=models[1], crossing=True)
    if prop is not None and previous_patch is not None:
        w = block_weight(previous_patch, rgb.shape[:2], device)
        free = 1.0 - smooth(w / 0.01)
        prop = replace(prop, support=prop.support * free)
    return prop, height


def gains(prop, flow, height, previous, rgb, names):
    values = {}
    state = None
    for tag in names:
        if tag == "net":
            v = torch.ones_like(height)
        elif tag == "review":
            v = prop.learned
        elif tag == "shared":
            v = along_edge(prop)
        elif tag == "motion":
            vote, state = refine_support(prop, flow, height, previous, rgb)
            v = vote * prop.learned
        else:
            raise ValueError(tag)
        values[tag] = v
    return values, state


def assemble(prop, height, gate, disk, maximum):
    return patch(prop, height, gate, disk, maximum=maximum)


class CrossingRenderer(StepRenderer):
    """Reuse support and the motion estimate, then query a second, disjoint band."""

    def __init__(self, weights, disk, strength, unit, maximum, mode):
        super().__init__(weights, disk, strength, unit, maximum)
        if mode not in ("net", "review", "motion", "shared"):
            raise ValueError(mode)
        self.mode = mode
        self.pending = None
        self.other = None
        self.history = None

    def observe(self, j, rgb, guide, anchor, tracked, scene, flow):
        if self.pending is not None:
            raise RuntimeError("Finish the previous step before the next one")
        super().observe(j, rgb, guide, anchor, tracked, scene, flow)
        self.pending = (rgb, guide, anchor, tracked, flow)
        self.other = None

    def complete(self, scene, local):
        if self.pending is None:
            raise RuntimeError("Missing frame observations")
        rgb, guide, anchor, tracked, flow = self.pending
        self.pending = None
        prop, z = detect(
            rgb,
            guide,
            anchor,
            tracked,
            scene,
            (self.head, self.verify),
            self.unit,
            self.strength,
            local=local,
            previous_patch=self.current,
        )
        if prop is None:
            self.history = None
            return
        values, self.history = gains(prop, flow, z, self.history, rgb, [self.mode])
        self.other = assemble(prop, z, values[self.mode], self.disk, self.maximum)

    def render(self, base, radius, focus):
        if self.pending is not None:
            raise RuntimeError("Complete scene construction before rendering")
        original = super().render(base, radius, focus)
        return composite(original, self.other, self.disk, radius, focus)
