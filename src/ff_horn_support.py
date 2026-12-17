"""Research-only guard for clear background in a defocused thin silhouette.

The reference full-review head and its original output are read-only.
All decisions use the tracked mask, its signed distance, optical fields,
and the original rendering branch. No image coordinates or instance label.
"""

import cv2
import numpy as np
import torch

from .ff_defocus import box, smooth
from .ff_shutter import background_radius, layer_mix


def thin_proximity(mask, width=9, *, extended_only=False):
    """Find narrow protrusions, then decay the correction outside their support."""
    if mask.dtype != bool or mask.ndim != 2 or width < 3 or width % 2 != 1:
        raise ValueError("Need a binary tracking mask and odd positive diameter")
    inside = mask.astype("uint8")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    if extended_only:
        # Discard isolated roughness near a large interior. Only protrusions
        # extending at least a full kernel diameter past a solid core qualify.
        core = cv2.erode(inside, kernel)
        if not core.any():
            return np.zeros_like(inside, dtype="f")
        reach = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
        narrow = inside * (reach > width)
    else:
        narrow = inside - cv2.morphologyEx(inside, cv2.MORPH_OPEN, kernel)
    if not narrow.any():
        return np.zeros_like(inside, dtype="f")
    d = cv2.distanceTransform(1 - narrow, cv2.DIST_L2, 5)
    progress = (2 - d / width).clip(0, 1)
    return progress * progress * (3 - 2 * progress)


def exit_weight(dist, signed, *, proximity=None, adjacent=None):
    """Transfer the learned split back to the existing optical control.

    Enforce zero modification on every mask pixel, any near occluder,
    in-focus exterior samples and where the shutter branch was disabled.
    Linear distance and radius are in native image pixels at the actual stop.
    """
    radius = background_radius(signed, dist)
    active = layer_mix(signed, dist, radius)
    far = smooth((-signed - 1.0) / 3.0) * smooth(((-signed) / radius.clamp_min(1.0) - 0.5) / 0.35)
    exterior = smooth((0.5 - dist) / 2.5)
    if adjacent is not None:
        before, after, step = adjacent
        if step not in (1, 2):
            raise ValueError("Expected first-neighbour mask distances")
        speed = box((after - before).abs() / step, 5)
        # Half a frame of exposure centred on this instant reaches a
        # quarter of the per-frame normal displacement on either side.
        exterior = smooth((-dist - 1.0 - 0.25 * speed) / 2.0)
    gate = far * exterior * (dist < 0).float() * (active > 0).float()
    if proximity is not None:
        gate = gate * proximity
    return gate


def revert(learned, control, weight):
    """Inputs and output are NCHW display values at the existing blend stage."""
    return torch.lerp(learned, control, weight)
