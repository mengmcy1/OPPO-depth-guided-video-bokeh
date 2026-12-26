"""Evidence from neighbours on two flat layers whose depth, opacity and colours are known."""

import unittest
from dataclasses import replace

import numpy as np
import torch
from torch.nn import functional as F

from src.aperture_renderer import srgb_to_linear
from src.ff_optical_gs import Layers, display
from src.ff_shutter import feasible
from src.ff_update import PARTS, UpdateNet, Views, aligned, feedback, grid_of, look, lowest, meet, slopes, solid, sweep

H, W, M = 96, 112, 16


def texture(seed, size=5):
    g = torch.Generator().manual_seed(seed)
    v = F.avg_pool2d(torch.rand(1, 3, H + 60, W + 60, generator=g), size, 1, size // 2)
    v = (v - v.mean()) * 2.2 + 0.5
    return v[..., 30 : 30 + H, 30 : 30 + W].clamp(0.03, 0.97)


def scene(front=1.0, back=0.0):
    x = grid_of(H, W, "cpu")
    distance = 26 - ((x[:, :1] - W / 2) ** 2 + (x[:, 1:] - H / 2) ** 2).sqrt()
    alpha = (0.5 + distance / 4).clamp(0, 1)
    fg, bg = srgb_to_linear(texture(1)) * alpha, srgb_to_linear(texture(2))
    d = torch.cat([torch.full_like(alpha, front), torch.full_like(alpha, back)], 1)
    return Layers(fg, bg, alpha, d, torch.zeros(1, 12, H, W), torch.zeros(1, 2, H, W)), distance


PLACES = torch.tensor([[4.0, 1.0], [-3.0, 2.0], [1.0, -5.0], [-2.0, -3.0], [5.0, -2.0], [2.5, 4.5]])


def views(s, margin=M):
    p = PLACES[:, :, None, None]
    wide = grid_of(H, W, "cpu", margin)
    f = look(torch.cat([s.fg, s.alpha], 1), wide + p * s.d[0, 0, 0, 0])
    b = look(s.bg, wide + p * s.d[0, 1, 0, 0])
    return Views(display(f[:, :3] + (1 - f[:, 3:]) * b), torch.ones(len(p), 1, H + 2 * margin, W + 2 * margin), p, margin)


def raw(s):
    return s.fg + (1 - s.alpha) * s.bg


INNER = (..., slice(14, -14), slice(14, -14))


class Evidence(unittest.TestCase):
    def test_right_layers_leave_no_mismatch(self):
        s, distance = scene(1.0, 0.2)
        v = views(s)
        e = feedback(s, display(raw(s)), v, slopes(v.pictures), distance)
        f, cover, sure, found, known = e.features, e.cover, e.sure, e.found, e.known
        self.assertLess(float(f[:, :4][INNER].abs().mean()), 0.03)
        rim = ((s.alpha > 0.1) & (s.alpha < 0.9) & (sure > 0.8))[INNER]
        self.assertGreater(int(rim.sum()), 100)
        self.assertLess(float((cover - s.alpha)[INNER][rim].abs().mean()), 0.06)  # the scenery itself is looked up, not given
        near = ((known > 0.5) & (s.alpha < 0.3))[INNER]
        self.assertLess(float((display(found) - display(s.bg))[INNER].abs().mean(1, keepdim=True)[near].mean()), 0.03)

    def test_step_points_to_the_right_depth(self):
        s, distance = scene(1.0, 0.0)
        v = views(s)
        off = replace(s, d=s.d + torch.tensor([0.15, -0.12])[None, :, None, None])
        f = feedback(off, display(raw(s)), v, slopes(v.pictures), distance).features
        front, back = f[:, 4 + 4 : 4 + 5], f[:, 4 + 6 + 4 + 4 + 4 : 4 + 6 + 4 + 4 + 5]
        self.assertAlmostEqual(float(front[INNER][(distance > 6)[INNER]].median()), -0.15, delta=0.06)
        self.assertAlmostEqual(float(back[INNER][(distance < -8)[INNER]].median()), 0.12, delta=0.05)

    def test_opacity_is_measured_from_changing_scenery(self):
        s, distance = scene()
        v = views(s)
        wrong = (s.alpha * 0.6).clamp(0, 1)
        bg, fg = feasible(raw(s), s.bg, wrong)
        e = feedback(replace(s, alpha=wrong, fg=fg, bg=bg), display(raw(s)), v, slopes(v.pictures), distance)
        cover, sure = e.cover, e.sure
        rim = ((s.alpha > 0.2) & (s.alpha < 0.8) & (sure > 0.8))[INNER]
        before, after = [(t - s.alpha)[INNER][rim].abs().mean() for t in (wrong, cover)]
        self.assertLess(float(after), 0.5 * float(before))

    def test_sweep_finds_both_depths(self):
        s, distance = scene(1.25, -0.25)
        planes = torch.linspace(-1.5, 3.0, 19)
        cost = sweep(display(raw(s)), s.alpha, s.d[:, :1], views(s), planes)
        d = lowest(cost[:, 1], planes)[:, :1]
        self.assertAlmostEqual(float(d[distance > 8].median()), 1.25, delta=0.1)
        self.assertAlmostEqual(float(d[INNER][(distance < -10)[INNER]].median()), -0.25, delta=0.1)
        hidden = lowest(cost[:, 2], planes)[:, :1]
        band = (distance > 0) & (distance < 2)
        self.assertLess(float((hidden[band] + 0.25).abs().median()), 0.25)

    def test_untrusted_motion_has_no_say(self):
        s, distance = scene()
        v = views(s)
        field = -v.place.expand(-1, -1, H, W).clone()
        field[3:] += 9.0
        trust = torch.ones(len(field), 1, H, W)
        trust[3:] = 0
        moving = replace(v, place=torch.zeros_like(v.place), subject_shift=field, subject_trust=trust)
        cover = lambda q: feedback(s, display(raw(s)), q, slopes(q.pictures), distance).cover[INNER]
        good = cover(replace(moving, pictures=v.pictures[:3], seen=v.seen[:3], place=moving.place[:3], subject_shift=field[:3], subject_trust=None))
        kept, lost = ((cover(q) - good).abs().mean() for q in (moving, replace(moving, subject_trust=None)))
        self.assertLess(float(kept), 0.5 * float(lost))

    def test_added_relief_is_consistent(self):
        s, distance = scene(1.0, 0.0)
        v = views(s, 0)
        x = grid_of(H, W, "cpu")
        relief = 0.3 * torch.sin(x[:, :1] / 30) + 0.004 * x[:, 1:]
        pictures, seen = aligned(v.pictures, np.repeat(np.eye(3)[None], len(PLACES), 0), 0, bend=v.place * relief)
        bent, rgb = Views(pictures, seen, v.place, 0), display(raw(s))
        error = lambda q: float(feedback(q, rgb, bent, slopes(pictures), distance).features[:, 3:4][INNER].mean())
        self.assertLess(error(replace(s, d=s.d + relief)), 0.4 * error(s))

    def test_opacity_survives_a_subject_that_was_not_followed(self):
        s, distance = scene()
        plain = torch.tensor([0.8, 0.3, 0.2])[None, :, None, None]
        s = replace(s, fg=plain * s.alpha)
        v = views(s)
        lost = replace(v, place=torch.zeros_like(v.place), subject_shift=-v.place.expand(-1, -1, H, W) + torch.tensor([7.0, -5.0])[None, :, None, None])
        at = grid_of(H, W, "cpu", M) + v.place  # what the neighbours' own masks say
        lost = replace(lost, covered=(look(F.max_pool2d(s.alpha, 5, 1, 2), at) > 0.1).float())
        wrong = (s.alpha * 0.7).clamp(0, 1)
        bg, fg = feasible(raw(s), s.bg, wrong)
        e = feedback(replace(s, alpha=wrong, fg=fg, bg=bg), display(raw(s)), lost, slopes(v.pictures), distance)
        rim = ((s.alpha > 0.2) & (s.alpha < 0.8) & (e.known > 0.6))[INNER]
        miss = lambda t: float((t - s.alpha)[INNER][rim].abs().mean())
        self.assertGreater(int(rim.sum()), 60)
        self.assertLess(miss(e.between[0]), 0.4 * miss(wrong))
        self.assertLess(miss(e.between[0]), miss(e.cover))

    def test_meet_solves_for_a_slanted_layer(self):
        x = grid_of(H, W, "cpu")
        depth = 0.5 + 0.01 * x[:, :1]
        p = torch.tensor([[5.0, 0.0]])[:, :, None, None]
        q = meet(-p * depth, x - p * depth)
        self.assertLess(float((q - x)[INNER].abs().max()), 0.02)

    def test_a_moving_subject_shows_its_opacity_but_no_depth(self):
        s, distance = scene(1.0, 0.0)
        v = views(s)
        moving = replace(v, place=torch.zeros_like(v.place), subject_shift=-v.place.expand(-1, -1, H, W))
        a, b = (feedback(s, display(raw(s)), t, slopes(v.pictures), distance) for t in (v, moving))
        self.assertLess(float((a.cover - b.cover).abs()[INNER].max()), 1e-3)
        steps = [4, 6, 8, 18, 20, 22]
        self.assertGreater(float(a.features[:, [5, 7, 9]][INNER].mean()), 0.1)
        self.assertEqual(float(b.features[:, steps].abs().max()), 0.0)
        planes = torch.linspace(-1.5, 3.0, 19)
        cost = sweep(display(raw(s)), s.alpha, s.d[:, :1], moving, planes)
        inside = (distance > 4)[0]
        self.assertLess(float((cost[:, 0].amax(0) - cost[:, 0].amin(0))[inside[0]].max()), 1e-4)
        self.assertLess(float(cost[:, 0][:, inside[0]].mean()), 0.02)


class Solid(unittest.TestCase):
    def test_dark_scenery_survives_behind_white(self):
        one, dark = torch.ones(1, 3, 4, 4), torch.full((1, 3, 4, 4), 0.05)
        alpha = torch.full((1, 1, 4, 4), 0.998)
        self.assertGreater(float(feasible(one, dark, alpha)[0].min()), 0.9)
        self.assertLess(float((feasible(one, dark, solid(one, dark, alpha))[0] - dark).abs().max()), 0.01)

    def test_soft_rims_and_possible_mixtures_stay(self):
        dark, alpha = torch.full((1, 3, 1, 5), 0.05), torch.tensor([0.0, 0.3, 0.7, 0.95, 1.0])[None, None, None]
        mixed = alpha * 0.6 + (1 - alpha) * dark
        self.assertLess(float((solid(mixed, dark, alpha) - alpha).abs().max()), 1e-6)
        self.assertLess(float((solid(torch.ones_like(dark), dark, alpha) - alpha)[..., :3].abs().max()), 1e-6)


class Network(unittest.TestCase):
    def run_net(self, **kw):
        torch.manual_seed(0)
        s, distance = scene()
        v = views(s, 16)
        net = UpdateNet(width=8, memory=4, rounds=2, **kw)
        return s, net(s, display(raw(s)), torch.zeros_like(s.alpha), distance, torch.zeros(1, 2, 1, 1), v, 6.4), net

    def test_closed_aperture_stays(self):
        s, out, net = self.run_net()
        with torch.no_grad():
            for p in net.head.parameters():
                p.add_(torch.randn_like(p))
        _, distance = scene()
        out = net(s, display(raw(s)), torch.zeros_like(s.alpha), distance, torch.zeros(1, 2, 1, 1), views(s), 6.4)
        for r in out:
            self.assertLess(float((raw(r) - raw(s)).abs().max()), 1e-5)
            self.assertTrue(bool(((r.d[:, 1:] <= r.d[:, :1]) | (s.alpha < 0.05)).all()))

    def test_parts_are_kept_apart(self):
        s, out, _ = self.run_net(parts=("front", "back"))
        self.assertTrue(torch.equal(out[-1].alpha, s.alpha) and torch.equal(out[-1].bg, s.bg))
        out[-1].d.sum().backward()

    def test_without_neighbours_the_pictures_do_not_matter(self):
        s, a, net = self.run_net(neighbours=False)
        _, distance = scene()
        v = views(s)
        b = net(s, display(raw(s)), torch.zeros_like(s.alpha), distance, torch.zeros(1, 2, 1, 1), Views(1 - v.pictures, v.seen, v.place, v.margin), 6.4)
        self.assertTrue(torch.equal(a[-1].d, b[-1].d))
        self.assertEqual(set(net.parts), set(PARTS))


if __name__ == "__main__":
    unittest.main()
