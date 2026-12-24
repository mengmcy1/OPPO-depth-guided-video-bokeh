"""Strong external baseline: SHARP's two-layer Gaussians with physical aperture averaging.

SHARP (Apple, arXiv 2512.10685) predicts 2 x 768 x 768 Gaussians from one image.
Render them from the same pupil positions, with the same focus command and the
same two-scalar depth alignment (subject mean, backing median) as our scenes.
No depth prior, mask or neighbour frame reaches the network. The mask only sets
focus and strength, which every method receives.
"""

import argparse
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F


def predictor(root):
    """Load the official network without its optional point-cloud export dependency."""
    if "plyfile" not in sys.modules:
        stub = types.ModuleType("plyfile")
        stub.PlyData = stub.PlyElement = None
        sys.modules["plyfile"] = stub
    sys.path.insert(0, str(root / "repo/src"))
    from sharp.models import PredictorParams, create_predictor

    net = create_predictor(PredictorParams())
    net.load_state_dict(torch.load(root / "sharp_2572gikvuh.pt", map_location="cpu", weights_only=True))
    return net.eval().cuda()


@torch.no_grad()
def scene(net, rgb, focal):
    """RGB bytes to metric camera-space Gaussians, following the official predict_image."""
    from sharp.utils.gaussians import unproject_gaussians

    h, w = rgb.shape[:2]
    x = torch.as_tensor(rgb.copy(), device="cuda").float().permute(2, 0, 1)[None] / 255
    x = F.interpolate(x, size=(1536, 1536), mode="bilinear", align_corners=True)
    ndc = net(x, torch.tensor([focal / w], device="cuda", dtype=torch.float32))
    k = torch.tensor([[focal, 0, w / 2, 0], [0, focal, h / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]], device="cuda", dtype=torch.float32)
    k[0] *= 1536 / w
    k[1] *= 1536 / h
    return unproject_gaussians(ndc, torch.eye(4, device="cuda"), k, (1536, 1536))


def raster(g, size, focal, offsets=None, focus=None, *, features=None, chunk=8):
    """Thin-lens views. offsets are pupil positions in metres, focus an inverse depth.

    Returns linear RGB (or features) and opacity for every pupil position.
    """
    from gsplat import rasterization

    w, h = size
    offsets = torch.zeros(1, 2, device="cuda") if offsets is None else offsets
    out = []
    for p in offsets.split(chunk):
        n = len(p)
        view = torch.eye(4, device="cuda")[None].repeat(n, 1, 1)
        view[:, :2, 3] = -p
        k = torch.eye(3, device="cuda")[None].repeat(n, 1, 1)
        k[:, 0, 0] = k[:, 1, 1] = focal
        shift = 0 if focus is None else p * focus * focal
        k[:, :2, 2] = k.new_tensor([w / 2, h / 2]) + shift
        colour = g.colors[0] if features is None else features
        y, a, _ = rasterization(
            g.mean_vectors[0], g.quaternions[0], g.singular_values[0], g.opacities[0], colour, view, k, w, h,
            packed=False, near_plane=1e-3, far_plane=1e4, rasterize_mode="classic",
            eps2d=0.0,  # as in the official renderer. The gsplat default of 0.3 blurs every view
        )
        out.append(torch.cat([y, a], -1))
    return torch.cat(out)


def inverse_depth(g, size, focal):
    """Expected inverse depth of the visible surface through the central pinhole."""
    rho = g.mean_vectors[0][:, 2:].reciprocal()
    y = raster(g, size, focal, features=rho)
    return y[0, ..., 0] / y[0, ..., 1].clamp_min(1e-4)


def align(rho, mask):
    """Subject mean and backing median of the predicted inverse depth."""
    m = torch.as_tensor(mask, device="cuda")
    top = rho[m].mean()
    behind = rho[~m & (rho < top)]
    floor = behind.median() if behind.numel() > 100 else rho[~m].median()
    return float(top), float(floor)


def refocus(g, size, focal, near, floor, command, disk):
    """command = (focus, radius) in the gauge subject 1, backing 0, blur radius in pixels."""
    focus, radius = [float(v) for v in command]
    gap = max(near - floor, 1e-6)
    aperture = radius / (gap * focal)
    y = raster(g, size, focal, disk * aperture, floor + focus * gap)
    return (y[..., :3] + 0 * y[..., 3:]).mean(0).permute(2, 0, 1)
