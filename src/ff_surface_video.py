"""Opt-in video inference for ordered camera-space Gaussians."""

from pathlib import Path

import cv2
import numpy as np
import torch

from .ff_context_gs import (
    evidence_gate,
    insert,
    qualify,
    unclaimed,
    validate_depth,
    verified_front,
)
from .ff_gs_scene import LocalGS
from .ff_motion_cover import MotionCover, sensor_inputs
from .ff_order_context import OrderContext, guidance, reduce_color, reduce_guide
from .ff_query_flow import batch_pairs, bidirectional_pairs
from .ff_query_inference import RADIUS, SIZE, resize, restore
from .ff_signed_layers import OrderedGaussians
from .ff_signed_observations import pack_observations
from .ff_video_models import load_raft, require_file


def clip_order(net, rgb, disparity, track, device):
    """Resolve order once per video. Blend overlapping context windows for long videos."""
    guide, a = reduce_guide(disparity, track)
    data = np.concatenate([reduce_color(rgb), guide], axis=1)
    n = len(data)
    window = min(25, n)
    if n < 2:
        raise ValueError("Need at least two frames")
    starts = [0]
    while starts[-1] + window < n:
        starts.append(min(starts[-1] + 17, n - window))
    total = torch.zeros(n, 4, *data.shape[-2:])
    norm = torch.zeros(n, 1, 1, 1)
    for j in starts:
        part = slice(j, j + window)
        u = torch.as_tensor(data[part], device=device)[None]
        ref = torch.as_tensor(a[part], device=device, dtype=torch.float32)[None]
        prediction = net(u, ref)[0].cpu()
        t = torch.arange(window)
        w = torch.minimum(t + 1, window - t).clamp_max(8).float()[:, None, None, None]
        total[part] += prediction * w
        norm[part] += w
    if not torch.isfinite(total).all() or not (norm > 0).all():
        raise FloatingPointError("Invalid clip evidence")
    return (total / norm).half()


def select_surface(cue, estimate, guard, original, guide, anchor):
    weight = qualify(cue, estimate)
    if guard in ("depth", "vacant", "ordered", "front"):
        weight = validate_depth(weight, guide)
    if guard in ("vacant", "ordered", "front"):
        weight = unclaimed(weight, original)
    if guard == "front":
        weight = verified_front(weight, estimate, guide, anchor)
    return weight


def materialize(base, estimate, weight, *, scale=1.0, ordered=True):
    combined = insert(base, estimate, weight, scale, ordered=ordered)
    return LocalGS.ordered(combined, original=base, gate=weight)


class SurfaceVideo:
    def __init__(self, weights, rgb, disparity, track, *, local=True, guard="vacant"):
        order, network = self.models(weights)
        self.initialize(network, clip_order(order, rgb, disparity, track, "cuda"), local, guard)

    @staticmethod
    def models(weights):
        root = Path(weights)
        net = OrderContext()
        net.load_state_dict(
            torch.load(require_file(root / "order.pt"), map_location="cpu", weights_only=True)
        )
        return net.eval().cuda(), restore(OrderedGaussians(), require_file(root / "signed.pt"))

    @classmethod
    def with_models(cls, models, rgb, disparity, track, *, guard):
        """Reuse loaded parameters across independent videos, never their temporal state."""
        order, network = models
        session = cls.__new__(cls)
        session.initialize(network, clip_order(order, rgb, disparity, track, "cuda"), True, guard)
        return session

    def initialize(self, network, context, local, guard):
        if guard not in ("none", "depth", "vacant", "ordered", "front"):
            raise ValueError("Unsupported surface acceptance rule")
        self.guard = guard
        self.net, self.context = network, context
        self.local = local
        self.index = -1
        self.scene = None
        self.active = []

    def observe(
        self,
        j,
        sensor,
        alignment,
        flow,
        head,
        prediction,
        base,
        *,
        guide=None,
        original=None,
        scale=1.0,
        anchor=None,
    ):
        if self.index + 1 != j:
            raise ValueError("Use a fresh ordered model per video")
        self.index = j
        self.scene = None
        role = self.context[j : j + 1].to(device=sensor.device, dtype=torch.float32)
        region = sensor.shape[-2:]
        if self.local:
            cue = evidence_gate(role, region)
            if cue is None:
                return
        if prediction is None:
            prediction = head(sensor)
        src = pack_observations(sensor, alignment, flow, prediction)
        estimate = self.net(src, order_hint=guidance(role, region, depth=False))
        if self.local:
            weight = select_surface(
                cue, estimate, self.guard, original if original is not None else base, guide, anchor
            )
            if weight is None:
                return
            self.scene = materialize(
                base, estimate, weight, scale=scale, ordered=self.guard in ("ordered", "front")
            )
        else:
            self.scene = LocalGS.ordered(estimate)
        self.active.append(j)

    def full_scenes(self, rgb, ctrl, cover_path, raft_path, reuse):
        if self.local:
            raise ValueError("Local insertion needs the existing camera")
        head = restore(MotionCover(), cover_path)
        raft = load_raft(raft_path)
        masks = np.stack(
            [
                cv2.resize(m.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
                for m in ctrl.masks
            ]
        )
        streams = bidirectional_pairs if reuse else batch_pairs
        for j, _, flow in streams(rgb, *raft):
            guide = resize(ctrl.profile[j].astype("f") / 255.0)
            sensor, alignment = sensor_inputs(rgb, masks, guide, ctrl.near[j], RADIUS, j, flow)
            self.observe(j, sensor, alignment, flow, head, None, None)
            yield j, self.scene


def render_byte(scene, disk, focus, radius, *, cull=False):
    """Same projected centers, footprint parameters and order at every aperture."""
    from .ff_query_inference import colors

    value = scene.render(disk * radius, focus, radius=radius, cull=cull)
    return colors(value.permute(1, 2, 0))
