"""One-pass inference on sensor observations, independent of evaluation and F2."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from route3_ovg_data import input_record, neighbors

from src.ff_bokeh import BokehLayers
from src.ovg_net import OVGNet, project, rays
from src.ovg_tear_head import TearHead, tear_features

ROOT = Path(__file__).resolve().parents[1]


def load_frozen():
    """Only model weights are needed for inference; no scene caches."""
    sys.path.insert(0, str(ROOT.parent / "dinov2-depthsplat-r13"))
    from dinov2.hub.backbones import dinov2_vits14

    encoder = dinov2_vits14(pretrained=False)
    encoder.load_state_dict(
        torch.load(ROOT / "models/OVG-Net/dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True)
    )
    net = OVGNet(encoder, learned_prior_selection=True)
    base = (
        ROOT / "outputs/route3-v2data-stage1-da3-farhyp-2026-11-30-01/training/A/1b/checkpoints/step-030000.pt"
    )
    tear = ROOT / "outputs/route3-v2data-A-modules-2026-12-07/tear/step-018000.pt"
    ck = torch.load(base, map_location="cpu", weights_only=True)
    h = torch.load(tear, map_location="cpu", weights_only=True)
    if h["geometry_sha256"] != hashlib.sha256(base.read_bytes()).hexdigest():
        raise ValueError("The tear model was trained with different frozen geometry")
    weights = dict(ck["model"], **ck["ema"])
    if set(weights) != {k for k in net.state_dict() if not k.startswith("encoder.")}:
        raise ValueError("Invalid front network checkpoint")
    net.load_state_dict(weights, strict=False)
    head = TearHead(75)
    head.load_state_dict(h["ema"])
    return net.eval().cuda().requires_grad_(False), head.eval().cuda().requires_grad_(False)


def load_layers(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = BokehLayers()
    model.load_state_dict(state["ema"])
    return model.cuda().eval().requires_grad_(False)


def window(images, data, index, intrinsics, device="cuda"):
    """Match frozen estimated-camera input; no ground-truth geometry required."""

    def view(i):
        rgb = images[i]
        z = np.zeros((3, *rgb.shape[:2]), np.float32)
        conf = np.zeros_like(z)
        z[1] = data["depth"][i]
        conf[1] = data["confidence"][i]
        return {"rgb": rgb, "depth": z, "confidence": conf, "pose": data["pose"][i], "K": intrinsics[i]}

    count = len(data["depth"])
    if count < 3:
        raise ValueError("At least three views are required")
    obs = input_record(view(index), [view(j) for j in neighbors(index, count)])
    return {k: torch.as_tensor(np.ascontiguousarray(v)[None], device=device) for k, v in obs.items()}


def observations(x, z, tears):
    """Only RGB, DA3, frozen geometry and two compensated neighbours."""
    ref = x["rgb"].clamp(0, 1).sqrt()
    k = x["K"]
    h, w = z.shape[-2:]
    xyz = rays(k, (h, w), k.dtype, k.device)[0] * z[0, ..., None]
    peers, residuals = [], []
    for i in range(2):
        grid, valid, zp = project(xyz, x["pose"][0], x["neighbor_pose"][0, i], x["neighbor_K"][0, i], (h, w))
        neighbor = torch.cat([x["neighbors"][:, i], x["neighbor_depth"][:, i, None]], 1)
        warped = F.grid_sample(
            neighbor, grid[None], mode="bilinear", padding_mode="border", align_corners=False
        )
        color = warped[:, :3].clamp(0, 1).sqrt()
        depth = warped[:, 3]
        ok = valid & (depth > 0)
        peers.append(torch.where(ok[:, None], color - ref, 0.0))
        residuals.append(torch.where(ok, (depth / zp.clamp_min(0.01) - 1).clamp(-1, 1), 0.0))
    e = torch.stack(peers)
    raw = x["prior_depth"][:, 1]
    a = torch.where(raw > 0, raw, z)
    logs = torch.stack(
        [
            z.log(),
            a.log(),
            x["prior_conf"][:, 1],
            tears.amax(1),
            torch.stack(residuals).mean(0),
            torch.stack(residuals).abs().amax(0),
            (z.log() - a.log()).clamp(-1, 1),
        ],
        1,
    )
    return torch.cat([ref, logs, e.mean(0), e.abs().amax(0)], 1)


def encode(net, tear, x):
    y = net(x, protect_residual=True, render_heads=False, return_features=True)
    z = y["depth1"]
    t = tear(tear_features(y["features"], x["rgb"], z.reciprocal()).half().float()).sigmoid()
    return observations(x, z, t), z, t
