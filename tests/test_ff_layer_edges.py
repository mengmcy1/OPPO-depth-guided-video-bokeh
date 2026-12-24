"""Silhouette colours and backing steps: exact through a closed aperture, no foreground dots, no in-between depths."""

import unittest

import torch

from src.ff_backing_range import bounded_backing, needed_opacity
from src.ff_depth_edges import settle
from src.ff_gap_fill import far_side
from src.ff_optical_gs import Layers
from src.ff_relief_shape import slope


def scene(alpha, raw, backing):
    front = raw - (1 - alpha) * backing
    n = alpha.shape[-1]
    d = torch.cat([torch.ones(1, 1, n, n), torch.zeros(1, 1, n, n)], 1)
    return Layers(fg=front, bg=backing, alpha=alpha, d=d, gs=torch.zeros(1, 12, n, n), use=torch.zeros(1, 2, n, n))


class LayerEdgeTest(unittest.TestCase):
    def setUp(self):
        n = 64
        x = torch.arange(n).float().expand(n, n)[None, None]
        self.distance = 32 - x  # subject on the left
        red, grey = torch.tensor([0.8, 0.1, 0.1]).view(1, 3, 1, 1), torch.full((1, 3, 1, 1), 0.3)
        self.inside = (self.distance > 0).float()
        self.raw = self.inside * red + (1 - self.inside) * grey
        self.grey = grey

    def broken(self, colour=None):
        """The last subject column got 60% opacity, so the backing had to absorb the rest."""
        alpha = self.inside.clone()
        alpha[..., 31] = 0.6
        backing = self.grey.expand_as(self.raw).clone()
        raw = self.raw.clone()
        if colour is not None:
            raw[..., 31] = colour
        backing[..., 31] = torch.tensor([1.0, 0.0, 0.0])[None, :, None]
        return scene(alpha, raw, backing), raw

    def test_foreground_dots_leave_the_backing(self):
        s, raw = self.broken()
        out = bounded_backing(s, self.distance)
        self.assertLess(float((out.bg[..., 31] - 0.3).abs().max()), 0.05)
        self.assertGreater(float(out.alpha[..., 31].min()), 0.9)
        self.assertLess(float((out.fg + (1 - out.alpha) * out.bg - raw).abs().max()), 1e-6)
        self.assertTrue(torch.equal(out.bg[..., :30], s.bg[..., :30]))

    def test_another_object_at_the_silhouette_is_left_alone(self):
        s, _ = self.broken(colour=torch.tensor([0.05, 0.1, 0.8])[None, :, None])
        out = bounded_backing(s, self.distance)
        self.assertTrue(torch.equal(out.alpha, s.alpha) and torch.equal(out.bg, s.bg))

    def test_needed_opacity_gives_a_valid_front(self):
        raw, back = torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32)
        a = needed_opacity(raw, back)
        front = raw - (1 - a) * back
        self.assertGreater(float(front.min()), -1e-5)
        self.assertGreater(float((a - front).min()), -1e-5)

    def test_in_between_depth_joins_the_nearer_side_and_ramps_stay(self):
        d = torch.zeros(1, 1, 32, 32)
        d[..., 16:] = -1.0
        d[..., 16] = -0.6
        out = settle(d, 12.0)
        self.assertEqual(set(out.unique().tolist()), {0.0, -1.0})
        ground = torch.linspace(-1, 0, 32).expand(1, 1, 32, 32).clone()
        self.assertTrue(torch.equal(settle(ground, 6.0), ground))

    def test_gaps_show_the_far_side(self):
        d = torch.zeros(48, 48)
        d[24:] = 1.0  # a near rock below
        colour = torch.where(d > 0, 0.9, 0.2).expand(3, 48, 48).clone()
        out, level = far_side(colour, d, reach=8)
        inner = (slice(None), slice(24, 30), slice(8, 40))
        self.assertLess(float((out[inner] - 0.2).abs().max()), 1e-4)
        self.assertLess(float(level[inner[1:]].abs().max()), 1e-4)
        self.assertTrue(torch.equal(out[:, :24], colour[:, :24]))
        self.assertTrue(torch.equal(out[:, 40:], colour[:, 40:]) and torch.equal(level[40:], d[40:]))
        # A near object cut by the frame goes on outside it.
        self.assertTrue(torch.equal(out[..., :8], colour[..., :8]) and torch.equal(level[:, :8], d[:, :8]))

    def test_slope_ignores_steps(self):
        d = torch.zeros(16, 16)
        d[:, 8:] = 5.0
        self.assertEqual(float(slope(d).abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
