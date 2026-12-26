"""Composites of real mattes with the frames around them, for a subject that moves on its own.

The static 3D scenes teach depth. They have hard edges and nothing in them moves. Here the
rim is soft from hair and motion, and it passes before other scenery in every neighbour,
which is what tells opacity and backing apart. The subject also bends, the alignment of
both layers is imperfect and the light varies, as in a video. In a share of the samples
it stands still before a moving camera instead, then its motion is parallax.
"""

from dataclasses import replace

import torch
from torch.nn import functional as F

from src.ff_contour import window
from src.ff_optical_gs import display
from src.ff_query_inference import RADIUS
from src.ff_relief import _box
from src.ff_relief_shape import render
from src.ff_update import Views, grid_of, inside, look, meet

from .contour_fit import Matte, slope, smooth
from .exposure import disk as random_disk
from .relief_data import crop
from .update_views import rolling


class Moving(Matte):
    rest = 0.35  # share of samples with a subject at rest

    def __init__(self, args):
        super().__init__(args)
        self.rolling = args.rolling

    def draw(self):
        s = super().draw()
        with torch.no_grad():
            s["views"], s["revealed"] = self.neighbours(s)
        return s

    def neighbours(self, s):
        front, back = self.samples.canvas
        size, side = self.samples.size, front.shape[-1]
        margin, rng = (side - size) // 2, self.samples.rng
        gpu = lambda v: torch.as_tensor(v, device="cuda", dtype=torch.float32)
        n, radius, level = int(rng.integers(3, 11)), float(s["controls"][0, 1]) * (1 - s["level"]), s["level"]
        wide = grid_of(size, size, "cuda", margin).expand(n, -1, -1, -1)
        field = lambda spread, cells: F.interpolate(gpu(rng.normal(0, spread, (n, 2, cells, cells))), (side, side), mode="bicubic", align_corners=True)
        turn, resting = rng.uniform(0, 6.2832), rng.random() < self.rest
        way = gpu([[torch.cos(torch.tensor(turn)), torch.sin(torch.tensor(turn))]])
        if resting:
            place = way * gpu(rng.uniform(-1.3, 1.3, (n, 1))) + gpu(rng.normal(0, 0.35, (n, 2)))
            place = (place * radius / (1 - level))[:, :, None, None].clamp(-margin, margin)
            shift = -place.expand(-1, -1, side, side)
            told = dict(place=place * (1 + rng.normal(0, 0.05)) + gpu(rng.normal(0, 0.02 * radius, (n, 2, 1, 1))))
        else:
            pace = radius * 0.3 * 10 ** rng.uniform(0, 1)
            step = gpu(rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5], (n, 1)) + rng.normal(0, 0.2, (n, 1)))
            move = (way * step * pace).clamp(-1.6 * margin, 1.6 * margin)[:, :, None, None] + gpu(rng.normal(0, 0.1 * pace, (n, 2, 1, 1)))
            bend = field(rng.choice([0.0, 0.5, 1.5, 4.0]), 5)
            place = gpu(rng.normal(0, 0.3 * radius, (n, 2, 1, 1))) * (rng.random() < 0.5)
            shift = move + bend
            error = field(0.35, 4) + gpu(rng.normal(0, 0.2, (n, 2, 1, 1)))
            # Flow fails in patches. Most failures are noticed, some are not.
            lost = (field(1.0, 6)[:, :1] > rng.uniform(1.0, 2.5)).float()
            noticed = (gpu(rng.random((n, 1, 1, 1))) < 0.8).float()
            if rng.random() < 0.15:  # a limb or a tail that flow did not follow at all, and nobody noticed
                error = error + field(4.0, 5)
            error = error + lost * gpu(rng.normal(0, 4.0, (n, 2, 1, 1)))
            cut = (..., slice(margin, side - margin), slice(margin, side - margin))
            missing = (field(1.0, 6)[:, :1] > rng.uniform(1.2, 3.0)).float()
            told = dict(place=place, subject_place=torch.zeros_like(place), subject_shift=(move + 0.9 * bend + error)[cut], subject_trust=(1 - lost * noticed)[cut], trust=(1 - missing)[cut])
        slip = field(rng.choice([0.05, 0.3, 0.8], p=[0.5, 0.35, 0.15]), 3)
        if rng.random() < 0.25:  # water, leaves or a crowd, different in every frame
            slip = slip + field(rng.uniform(1.0, 4.0), 14) * (field(1.0, 3)[:1, :1] > rng.uniform(-1.5, 0.5))
        f = look(front[None], meet(shift, wide, margin=margin), margin)
        if not resting:  # far away in time the subject has left, and only the scenery is of use
            gone = gpu(rng.random((n, 1, 1, 1)) < rng.uniform(0, 0.6))
            f, told["subject_shift"] = f * (1 - gone), told["subject_shift"] + 1e3 * gone
        # Real scenery is not flat. Its relief moves with the camera only.
        relief = rolling(side, rng, 0.6) if rng.random() < self.rolling else torch.zeros(1, 1, side, side, device="cuda")
        b = look(back[None], wide + place * (level + relief) + slip, margin)
        inner = crop(relief, margin, margin, size, 0)
        s["relief"], s["scene"] = inner, replace(s["scene"], d=torch.cat([s["scene"].d[:, :1], s["scene"].d[:, 1:] + inner], 1))
        s["signed"] = s["signed"] + RADIUS * inner * (1 - s["scene"].alpha)
        # The tracked mask of the neighbour, a little wide and a little wrong.
        slack = 2 * int(rng.integers(1, 5)) + 1
        wander = field(0.6, 4)
        covered = look(F.max_pool2d((f[:, 3:] > rng.uniform(0.15, 0.5)).float(), slack, 1, slack // 2), grid_of(side, side, "cuda") + wander)
        covered = _box(covered, 3) * (rng.random() < 0.85)
        gain = 1 + gpu(rng.normal(0, 0.02, (n, 3, 1, 1)))
        pictures = display(f[:, :3] + (1 - f[:, 3:]) * b) * gain
        pictures = (pictures + gpu(rng.normal(0, 0.008)) * torch.randn_like(pictures)).clamp(0, 1)
        at = grid_of(size, size, "cuda") - place * (level + inner)
        clear = (look(f[:, 3:], at.expand(-1, -1, size, size), margin) < 0.3).float() * inside(at.expand(-1, -1, size, size), size, size, margin)
        return Views(pictures, torch.ones_like(pictures[:, :1]), margin=margin, covered=covered, **told), clear.amax(0, keepdim=True)

    def loss(self, net, weights, pad=16, decay=0.8):
        s = self.draw()
        near, inner = window(s["dist"], 16.0, 26.0), (..., slice(pad, -pad), slice(pad, -pad))
        mean = lambda v, w: (v * w)[inner].sum() / w[inner].sum().clamp_min(100)
        cover, back = s["front"][None, 3:], s["back"] if s["back"].ndim == 4 else s["back"][None]
        rounds = net(s["scene"], s["rgb"], s["signed"], s["dist"], s["scale"], s["views"], RADIUS)
        rounds = [replace(q, d=torch.cat([q.d[:, :1], q.d[:, 1:] - s["relief"]], 1)) for q in rounds]
        parts = dict.fromkeys(("front", "back", "colour", "cover"), 0.0)
        for t, scene in enumerate(rounds):
            share = decay ** (len(rounds) - 1 - t)
            parts["front"] = parts["front"] + share * mean(smooth((scene.d[:, :1] - 1) * RADIUS), (cover > 0.05).float())
            parts["back"] = parts["back"] + share * mean(smooth((scene.d[:, 1:] - s["level"]) * RADIUS), torch.ones_like(cover))
            if "colour" in net.parts:
                parts["colour"] = parts["colour"] + share * mean(smooth(display(scene.bg) - display(back)).mean(1, keepdim=True), near * (0.3 + 0.7 * s["revealed"]) * (cover > 0.02))
            if "cover" in net.parts:
                soft, miss = ((cover > 0.02) & (cover < 0.98)).float(), smooth(scene.alpha - cover)
                parts["cover"] = parts["cover"] + share * (0.5 * mean(miss, near * soft) + 0.5 * mean(miss, near * (1 - soft)) + slope(scene.alpha - cover, near, inner))
        image = display(render(rounds[-1], s["controls"], random_disk(16, self.samples.rng), fill=True))
        edge = F.max_pool2d(cover, 15, 1, 7) + F.max_pool2d(-cover, 15, 1, 7)
        e, w = image - s["truth"], (1 + 4 * edge).expand(len(image), -1, -1, -1)
        parts["optics"] = mean(smooth(e).mean(1, keepdim=True), w) + 0.25 * sum(mean(smooth(e - e.roll(1, a)).mean(1, keepdim=True), w) for a in (-1, -2))
        return sum(weights[k] * v for k, v in parts.items()), {"moving_" + k: float(v) for k, v in parts.items()}
