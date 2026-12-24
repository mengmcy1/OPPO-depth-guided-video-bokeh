"""B scenes in the gauge used by the video path, with a correct subject mask.

Deployment defines focus on the tracked subject and strength by its distance to
the backing. Reproduce that on B with two scalars per scene (subject mean and
backing median of the labels), shared by every compared method. They calibrate
the camera command, and no prediction depends on them.
"""

import json
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from route3_ff_optics import train
from torch.nn import functional as F

from src.ff_alpha import distance
from src.ff_disparity import RADIUS as STRENGTH
from src.ff_optical_gs import Layers
from src.ff_query_inference import RADIUS, layers
from src.ff_query_observations import sensor_channels
from src.ff_rack import split_image
from src.ff_relief import scale_cues
from src.ff_video_priors import lens_profile

from . import data as queries

FULL = (0, 0, 512, 0)


@dataclass
class Scene:
    name: str
    item: object
    x: torch.Tensor  # 1 x 5 x H x W bytes, corrected mask distance
    rgb: torch.Tensor
    signed: torch.Tensor  # calibrated disparity offset from the subject, in RADIUS pixels
    dist: torch.Tensor
    base: Layers  # deployed prediction, single front plane
    height: torch.Tensor  # true relief, subject mean 0, backing median -1
    solid: torch.Tensor
    command: torch.Tensor  # near and far focus at f/1.4 and f/2, in the same gauge
    scale: torch.Tensor  # global reliability cues
    bank: torch.Tensor  # backgrounds retrieved from other frames
    span: float  # blur radius in pixels between subject and backing at f/1.4
    gauge: tuple = None  # offset, strength, top, gap: label disparity y to scene depth 1 + ((y - offset) / strength - top) / gap


class Masks:
    def __init__(self, root):
        self.info = json.loads((root / "masks.json").read_text())
        self.bits = np.load(root / "masks.npy", mmap_mode="r")

    def __getitem__(self, name):
        return np.unpackbits(self.bits[self.info["names"].index(name)], axis=-1).astype(bool)


def load(name, masks, plate, query, member=None):
    """masks set the focus and the depth gauge, member the front pixels (default: the same)."""
    item = train.Data(name)
    mask = masks[name]
    front = mask if member is None else member[name]
    raw = np.asarray(item.x[:, :, :5])
    x = np.concatenate(sensor_channels(raw[:, :, :3], front, raw[:, :, 3]), 2)
    x = torch.as_tensor(x.copy(), device="cuda").permute(2, 0, 1)[None].contiguous()
    profile, near, _ = lens_profile(raw[None, :, :, 3].copy(), mask[None])
    guide = torch.as_tensor(profile[0], device="cuda")[None, None].float() / 255
    signed = 0.8 * STRENGTH * (guide - float(near[0]))
    dist = torch.as_tensor(distance(front), device="cuda")[None, None].clamp(-120, 120)
    rgb = x[:, :3].float() / 255
    first = layers(split_image(plate, rgb, dist, signed, float(near[0]), 0.8 * STRENGTH, extend=False))
    bank = queries.load_bank(name, FULL, x, "long")
    base = query(first, x, bank)[0]

    y = torch.as_tensor(np.array(item.y), device="cuda").float().permute(2, 0, 1)
    offset, strength = item.meta["lens"] / item.meta["focus"][1], item.meta["strength"]
    valid = (y[1] > 0) & torch.isfinite(y[1])
    z = (y[1] - offset) / strength
    actor = (y[0] > 0.98) & valid
    if actor.sum() < 50 or ((y[0] < 0.02) & valid).sum() < 50:
        raise ValueError("Needs both a labelled subject and a visible background")
    chosen = actor & torch.as_tensor(mask, device="cuda")
    top, floor = z[chosen if chosen.sum() > 50 else actor].mean(), z[(y[0] < 0.02) & valid].median()
    gap = float(top - floor)
    if not gap >= 0.25:
        raise ValueError("Subject and background are not separated")
    command = torch.as_tensor(item.commands, device="cuda").clone().float()
    command[:, 0] = (command[:, 0] - floor) / gap
    command[:, 1] *= gap
    height = torch.where(valid, (z - top) / gap, torch.zeros_like(z))[None, None]
    if not torch.isfinite(height).all():
        raise FloatingPointError(name)
    return Scene(name, item, x, rgb, signed, dist, base, height, actor[None, None], command, scale_cues(signed, dist, RADIUS), bank, float(command[0, 1]),
                 (float(offset), float(strength), float(top), gap))


def extended(scene):
    """True relief continued a few pixels past the solid actor, for its soft rim."""
    w = scene.solid.float()
    total = F.avg_pool2d(w, 17, 1, 8)
    mean = F.avg_pool2d(scene.height * w, 17, 1, 8) / total.clamp_min(1e-5)
    known = scene.solid | (total > 0.01)
    return torch.where(scene.solid, scene.height, mean), known


def crop(v, a, b, n, aug):
    v = v[..., a : a + n, b : b + n]
    if aug & 1:
        v = v.flip(-2)
    if aug & 2:
        v = v.flip(-1)
    if aug & 4:
        v = v.transpose(-1, -2)
    return v


def crop_layers(s, *box):
    return Layers(*[crop(getattr(s, k), *box) for k in ("fg", "bg", "alpha", "d", "gs", "use")])


def radius():
    return RADIUS


def seeded(cv=1):
    cv2.setNumThreads(cv)
