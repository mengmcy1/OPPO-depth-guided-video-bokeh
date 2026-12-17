"""Motion exposure training only. No evaluation clip or real-video data.

The RGB shutter-average, tracking mask, and approximate two-plane control
are the input. The hidden plate and coverage are used strictly as labels.
The near-focus reference is from the original motion generator. For moving
focus we form a second independent 64-point exposure from the recorded
premultiplied layers. Skip panning backgrounds and extra strips here since
their shutter samples cannot be paired from exposure averages.
"""

import json
from bisect import bisect_right

import cv2
import numpy as np
import torch
from route3_ff_motion.plate_data import PLATES
from route3_ff_motion.scene import manifest

from src.aperture_renderer import srgb_to_linear
from src.ff_optical_gs import display, pull_views
from src.ff_quadrature import pupil
from src.ff_shutter import feasible


class Exposures:
    def __init__(self):
        fg, bg = manifest()
        actors = {a["asset_id"] for a in fg["train"]}
        scenes = {b["asset_id"] for b in bg["train"]}
        self.raw = []
        self.names = []
        self.radii = []
        for path in sorted((PLATES / "train").glob("????.npz")):
            with np.load(path) as z:
                meta = json.loads(str(z["info"]))
                select = [i for i, m in enumerate(meta) if m["kind"] in ("still", "motion")]
                for i in select:
                    item = meta[i]
                    if item["name"] not in actors or item["bg"] not in scenes:
                        raise ValueError("Training split mismatch")
                    self.names.append(item["name"])
                    self.radii.append(item["k"])
                pixels = z["images"][select]
                assert (pixels[:, :, :, 11] == 255).all()
                self.raw.append(pixels)
        self.offset = np.cumsum([len(c) for c in self.raw]).tolist()
        if len(self.names) != 2868 or len(set(self.names)) != 717:
            raise RuntimeError("Need two stable-camera examples per training round")
        self.nodes = pupil(64, 1.0, device="cuda", dtype=torch.float32, scheme="golden")
        self.queue = []

    @torch.no_grad()
    def sample(self, rng, size):
        if not self.queue:
            self.queue = list(range(len(self.names)))
            rng.shuffle(self.queue)
        i = self.queue.pop()
        block = bisect_right(self.offset, i)
        pos = i - (self.offset[block - 1] if block else 0)
        row = self.raw[block][pos]
        if not 48 <= size <= len(row):
            raise ValueError(size)
        if rng.random() < 0.5:
            row = row[:, ::-1]
        if rng.random() < 0.5:
            row = row[::-1]
        a, b = [rng.randrange(len(row) - size + 1) for _ in range(2)]
        row = row[a : a + size, b : b + size].copy()
        # Inputs use only RGB and the perturbed mask. Simulate focus priors
        # with smooth spatial changes and a shifted, soft disparity boundary.
        y, x = np.mgrid[:size, :size].astype("f")
        xx = x + rng.uniform(-6, 6)
        yy = y + rng.uniform(-6, 6)
        dist = row[:, :, 9].astype("f") / 6.0 - 20
        track = (dist > 0).astype("f")
        cue = cv2.remap(track, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cue = cv2.GaussianBlur(cue, (0, 0), rng.uniform(1.0, 10.0))
        far = rng.uniform(0, 0.4)
        near = rng.uniform(far + 0.08, 1.0)
        g = far + cue * (near - far)
        noise = np.random.default_rng(rng.randrange(1 << 32)).normal(size=(4, 4)).astype("f")
        q = 255 * (
            g + rng.uniform(0, 0.09) * cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC)
        )
        features = np.dstack([row[:, :, :3], q, 128 + 5 * dist]).clip(0, 255).round().astype("uint8")
        v = torch.as_tensor(features, device="cuda").permute(2, 0, 1)[None]
        # Label-only path.
        values = torch.as_tensor(row, device="cuda").permute(2, 0, 1).float() / 255
        alpha = values[10]
        radius = float(self.radii[i])
        dest = 0.0 if rng.random() < 0.55 else rng.random()
        commands = values.new_tensor([[1, radius], [dest, radius]])
        linear = srgb_to_linear(values[:3])
        plate, pm = feasible(linear, srgb_to_linear(values[6:9]), alpha[None])
        ones = torch.ones_like(alpha)
        t = commands[1:2, 0]
        rays = self.nodes * radius
        fg = pull_views(torch.cat([pm, alpha[None]], 0), ones, rays, t)
        bg = pull_views(plate, 1 - ones, rays, t)
        ref = display((fg[:, :3] + (1 - fg[:, 3:]) * bg).mean(0))
        truth = torch.stack([values[3:6], ref])
        edge = (v[0, 4].float().sub(128).abs() <= 40).float()
        y = torch.stack([alpha, 1 + alpha * radius, ones, edge])
        return ("am-" + self.names[i], (v, y, truth, commands, 1.0))


def motion_regularizer(pred, batch):
    y = batch[1]
    alpha = y[0]
    rear = (y[2] > 0).float()
    df, db = pred.d[0]
    occ = (pred.alpha[0, 0] - alpha).abs()
    # Direct support for the tracked plane and the static backing.
    return 0.065 * occ.mean() + 0.022 * ((df - 1).abs() * alpha + (1.05 - alpha) * db.abs() * rear).mean()
