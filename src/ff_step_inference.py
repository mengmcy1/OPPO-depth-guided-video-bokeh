"""Opt-in untracked depth steps for the motion renderer.

A clip has one short confirmation history. A frame has at most one local
overlay with two surfaces. It can be stored separately from the unchanged
LocalGS snapshot and rerendered without the neural networks or input flow.
"""

from pathlib import Path

import numpy as np
import torch

from .aperture_renderer import srgb_to_linear
from .ff_aperture_motion import Patch, motion_weight, patch, targeted
from .ff_depth_step import StepHead, StepVerifier
from .ff_query_inference import colors, restore
from .ff_sparse_pupil import from_footprints
from .ff_step_history import commit_to_edge, retain
from .ff_step_layers import propose


def refine_support(prop, flow, height, previous, rgb, *, remember=True, at_step=True):
    scores = motion_weight(prop, height, torch.as_tensor(np.stack(flow), device=height.device))
    if remember:
        gate, previous = retain(
            rgb, scores[0, 0].cpu().numpy(), (prop.support * prop.learned)[0, 0].cpu().numpy(), previous
        )
        if at_step:
            gate = commit_to_edge(gate, prop.edge[0, 0].cpu().numpy())
        scores = torch.as_tensor(gate, device=height.device)[None, None]
    return scores, previous


def composite(base, block, disk, radius, focus):
    """Blend the local alternative in linear light with the selected base frame."""
    if block is None:
        return base
    out = targeted(block, disk, radius, focus)
    raw = base[block.roi]
    if raw.shape != out.shape or base.dtype != np.uint8:
        raise ValueError("The overlay requires the uncropped RGB8 output sensor")
    before = srgb_to_linear(torch.as_tensor(raw, device=out.device).float() / 255.0)
    image = base.copy()
    image[block.roi] = colors(torch.lerp(before, out, block.active[..., None]))
    return image


def store_patch(path, block):
    """Store the compact point-selection masks and the prefilter inputs."""
    y, x = block.roi
    b = block.bank
    data = {k: getattr(b, k) for k in ("first", "second", "near", "far", "alpha", "raw", "depth")}
    data.update(active=block.active, plate=block.plate)
    arrays = {k: value.detach().cpu().numpy() for k, value in data.items()}
    with Path(path).open("xb") as f:
        np.savez_compressed(
            f,
            version=1,
            roi=[y.start, y.stop, x.start, x.stop],
            gauge=block.gauge,
            maximum=b.maximum,
            probes=b.probe_count,
            **arrays,
        )


def load_patch(path, device="cuda"):
    with np.load(path, allow_pickle=False) as archive:
        if int(archive["version"]) != 1:
            raise ValueError("Unexpected step snapshot version")
        y0, y1, x0, x1 = map(int, archive["roi"])
        if min(y0, x0) < 0 or y1 <= y0 or x1 <= x0:
            raise ValueError("Invalid step bounds")

        def get(k):
            a = archive[k]
            h, w = y1 - y0, x1 - x0
            shape = (3, h, w) if k in ("plate", "raw") else (h, w)
            dtype = np.bool_ if k in ("first", "second") else np.float32
            if a.dtype != dtype or a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Invalid step field {k}")
            return torch.as_tensor(a, device=device)

        maximum, gauge = float(archive["maximum"]), float(archive["gauge"])
        if not np.isfinite([maximum, gauge]).all() or min(maximum, gauge) < 0:
            raise ValueError("Invalid rendering range")
        plate = get("plate")
        b = from_footprints(
            get("near"),
            get("far"),
            get("alpha"),
            get("raw"),
            plate,
            get("depth"),
            get("first"),
            get("second"),
            maximum,
            int(archive["probes"]),
        )
        return Patch((slice(y0, y1), slice(x0, x1)), b, plate, get("active"), gauge)


class StepRenderer:
    """Receive each already-processed frame once, and rerender many lens settings."""

    def __init__(self, weights, disk, strength, unit, maximum):
        self.head = restore(StepHead(), weights / "oriented/head.pt")
        self.verify = restore(StepVerifier(), weights / "verify/head.pt")
        self.unit = unit
        self.maximum = maximum
        self.strength = strength
        self.disk = disk
        self.previous = None
        self.current = None
        self.index = -1

    @torch.no_grad()
    def observe(self, j, rgb, guide, anchor, tracked, scene, flow):
        if j != self.index + 1:
            raise ValueError("Use a fresh StepRenderer for each consecutive clip")
        self.index = j
        device = scene.alpha.device
        height = (torch.as_tensor(guide, device=device) - float(anchor))[None, None] * self.strength
        x = torch.as_tensor(rgb, device=device).permute(2, 0, 1)[None].float() / 255
        excluded = torch.as_tensor(tracked, device=device)[None, None] | (scene.alpha > 0.01)
        if scene.blocker is not None:
            excluded |= scene.blocker[0][None, 3:4] > 0.01
        prop = propose(x, height, excluded, self.unit, self.head, verifier=self.verify)
        if prop is None:
            self.previous = self.current = None
            return
        scores, self.previous = refine_support(prop, flow, height, self.previous, rgb)
        self.current = patch(prop, height, scores * prop.learned, self.disk, maximum=self.maximum)

    def render(self, base, radius, focus):
        return composite(base, self.current, self.disk, radius, focus)
