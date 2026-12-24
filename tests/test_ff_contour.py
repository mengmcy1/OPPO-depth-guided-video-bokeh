import unittest

import torch

from src.ff_contour import PARTS, ContourNet, window
from src.ff_optical_gs import Layers

H = W = 96


def scene(seed=0):
    g = torch.Generator().manual_seed(seed)
    rand = lambda *s: torch.rand(*s, generator=g)
    x = torch.arange(W).float().expand(H, W)[None, None]
    distance = x - 48
    alpha = ((distance + 5) / 10).clamp(0, 1)
    raw = 0.1 + 0.8 * rand(1, 3, H, W)
    bg = 0.1 + 0.8 * rand(1, 3, H, W)
    fg = torch.minimum((raw - (1 - alpha) * bg).clamp_min(0), alpha)
    layers = Layers(fg, bg, alpha, torch.cat([torch.ones_like(alpha), 0.3 * rand(1, 1, H, W)], 1), torch.zeros(1, 12, H, W), torch.zeros(1, 2, H, W))
    bank = (rand(1, 8, 10, H, W) * 255).byte()
    return layers, (rand(1, 3, H, W), distance / 10, distance, torch.tensor([[0.2, 0.5]])[..., None, None], bank, 6.4)


class Contour(unittest.TestCase):
    def wild(self, parts=PARTS):
        torch.manual_seed(1)
        net = ContourNet(parts=parts).eval()
        for m in (net.head, net.pick):
            torch.nn.init.normal_(m.weight, 0, 0.5)
        return net

    @torch.no_grad()
    def test_closed_aperture_and_far_pixels_are_kept_for_any_weights(self):
        s, x = scene()
        out = self.wild().revise(s, *x)
        raw = lambda v: v.fg + (1 - v.alpha) * v.bg
        torch.testing.assert_close(raw(out), raw(s), atol=2e-6, rtol=0)
        self.assertGreater(float((out.alpha - s.alpha).abs().max()), 0.05)
        far = window(x[2]) == 0
        for k in ("fg", "bg", "alpha", "d"):
            a, b = getattr(out, k), getattr(s, k)
            self.assertTrue(torch.equal(a[far.expand_as(a)], b[far.expand_as(b)]))
        self.assertGreaterEqual(float(out.fg.min()), -1e-6)
        self.assertLessEqual(float((out.fg - out.alpha).max()), 1e-5)

    @torch.no_grad()
    def test_measured_depth_of_visible_scenery_is_kept(self):
        s, x = scene()
        out = self.wild().revise(s, *x)
        visible = (s.alpha == 0) & (out.d[:, :1] >= s.d[:, 1:] + 0.02)
        torch.testing.assert_close(out.d[:, 1:][visible], s.d[:, 1:][visible])
        self.assertGreater(float((out.d[:, 1:] - s.d[:, 1:]).abs()[s.alpha > 0.7].max()), 0.02)

    @torch.no_grad()
    def test_front_stays_in_front(self):
        s, x = scene()
        out = self.wild().revise(s, *x)
        self.assertGreaterEqual(float((out.d[:, 0] - out.d[:, 1]).min()), 0.019)

    @torch.no_grad()
    def test_only_the_selected_parts_change(self):
        s, x = scene()
        out = self.wild(("front",)).revise(s, *x)
        torch.testing.assert_close(out.alpha, s.alpha)
        torch.testing.assert_close(out.d[:, 1], s.d[:, 1])
        self.assertGreater(float((out.d[:, 0] - s.d[:, 0]).abs().max()), 0.02)

    def test_every_part_receives_a_gradient_at_the_start(self):
        s, x = scene()
        net = ContourNet().train()
        out = net.revise(s, *x)
        (out.d.square().mean() + out.alpha.square().mean() + out.bg.square().mean()).backward()
        for channel in (0, 1, 2, 4):
            self.assertGreater(float(net.head.weight.grad[channel].abs().max()), 0)
        self.assertGreater(float(net.pick.weight.grad.abs().max()), 0)


if __name__ == "__main__":
    unittest.main()
