"""Lens-independent measurements for ordered surface prediction.

The frozen motion network supplies unthresholded evidence, never the final
decision. Two color samples are retrieved separately for the tracked
subject and the surface farther away.
"""

import numpy as np
import torch

from .ff_motion_cover import sensor_inputs
from .ff_occluder_query import retrieve
from .ff_optical_gs import display

FEATURES = 31


def measurements(head, rgb, c, j, flow):
    x, align = sensor_inputs(rgb, c.masks, c.guide[j], c.anchors[j], c.scale, j, flow)
    pred = head(x)
    return pack_observations(x, align, flow, pred)


def pack_observations(x, align, flow, pred):
    """Use a motion prediction shared with the legacy renderer, before any selection."""
    backward = torch.as_tensor(np.stack([f[1] for f in flow]), device=x.device).permute(0, 3, 1, 2)
    actor, far = retrieve(*align, backward, pred.opacity)
    cues = torch.cat(
        [pred.opacity, pred.lead / 1.6, display(actor.rgb), actor.weight, display(far.rgb), far.weight], 1
    )
    value = torch.cat([x, (cues.clamp(0, 1) * 255).round().byte()], 1)
    if value.shape[1] != FEATURES:
        raise ValueError(value.shape)
    return value
