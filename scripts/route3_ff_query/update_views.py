"""Neighbours on the grid of a training crop, and random depth for them. Shared by update_fit and update_motion."""

import numpy as np
import torch
from torch.nn import functional as F

from src.ff_update import aligned

from .relief_data import crop

MARGIN = 24


def warped(pictures, planes, box, margin=MARGIN, bend=None):
    """Neighbours on the grid of a crop, margin pixels beyond it. pictures is n x 3 x H x W in bytes."""
    a, b, n, aug = box
    whole = (0, 0, 10**6, aug)
    return [crop(v, *whole).contiguous() for v in aligned(pictures.cuda().float() / 255, np.stack(planes), margin, (a, b), (n, n), bend)]


def rolling(side, noise, spread, *, steepest=0.012):
    """A smooth random depth, 1 x 1 x side x side, changing by at most about steepest per pixel."""
    cells = int(noise.integers(2, 6))
    field = noise.normal(0, noise.uniform(0, spread), (1, 1, cells, cells)) + noise.normal(0, spread / 2)
    field = F.interpolate(torch.as_tensor(field, dtype=torch.float32, device="cuda"), (side, side), mode="bicubic", align_corners=True)
    steep = max(float(field.diff(dim=k).abs().max()) for k in (-1, -2))
    return field * min(1.0, steepest / max(steep, 1e-6))


def close(motion, radius, low, high):
    return [j for j, (_, p) in motion.items() if low * radius < np.linalg.norm(p) < high * radius]
