import unittest
from dataclasses import replace

import numpy as np
import torch

from src.ff_background_store import pixels
from src.ff_optical_gs import Layers, display
from src.ff_parallax import carry, fit, offset, rectify, solve_view, verdict
from src.ff_relief_shape import render

H = W = 128


def move(plane, direction, uv, d):
    p = torch.cat([uv, torch.ones_like(uv[..., :1])], -1) @ torch.as_tensor(plane).T + d[..., None].double() * torch.as_tensor(direction)
    return p[..., :2] / p[..., 2:]


class Motion(unittest.TestCase):
    def setUp(self):
        self.uv = pixels(H, W, "cpu")
        self.subject = torch.zeros(H, W, dtype=torch.bool)
        self.subject[50:80, 55:80] = True
        self.plane = np.array([[1.01, 0.005, 2.0], [-0.004, 0.995, -1.0], [2e-5, -1e-5, 1.0]])
        self.direction = np.array([4.0, -1.5, 0.0])

    def solve(self, d, noise=0.0):
        torch.manual_seed(0)
        flow = move(self.plane, self.direction, self.uv, d) - self.uv + noise * torch.randn(H, W, 2)
        return solve_view(d, flow, torch.ones(H, W), self.uv, self.subject, stride=2)

    def test_a_small_subject_over_flat_ground_fixes_the_parallax(self):
        plane, direction, residual = self.solve(self.subject.float())
        truth, found = offset(self.plane, self.direction, (67, 65)), offset(plane, direction, (67, 65))
        self.assertLess(float(np.linalg.norm(found - truth)), 0.05)
        self.assertLess(residual, 0.2)

    def test_noise_does_not_make_the_subject_an_outlier(self):
        plane, direction, _ = self.solve(self.subject.float() + 0.1 * torch.rand(H, W), noise=0.2)
        truth, found = offset(self.plane, self.direction, (67, 65)), offset(plane, direction, (67, 65))
        self.assertLess(float(np.linalg.norm(found - truth)), 0.4)

    def test_a_subject_without_support_is_refused(self):
        self.subject[:] = False
        self.assertIsNone(self.solve(torch.zeros(H, W)))

    def test_rectified_ground_does_not_move(self):
        y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
        image = torch.stack([(x / 9).sin(), (y / 7).cos(), ((x + y) / 11).sin()]) * 0.4 + 0.5
        shift = np.array([[1, 0, 3.0], [0, 1, -2.0], [0, 0, 1]])
        other = torch.roll(image, (-2, 3), (-2, -1))
        back, ok = rectify(other, shift)
        inner = ok.clone()
        inner[:8], inner[-8:], inner[:, :8], inner[:, -8:] = False, False, False, False
        self.assertLess(float((back - image).abs().amax(0)[inner].max()), 0.01)


class Carry(unittest.TestCase):
    def test_the_correction_follows_the_subject_and_the_backing_stays_behind(self):
        x = torch.arange(W).float().expand(H, W)[None, None]
        zero = torch.zeros(1, 3, H, W)
        s = Layers(zero, zero, (x > 60).float(), torch.cat([torch.ones_like(x), torch.zeros_like(x)], 1), zero, zero)
        change = torch.cat([(x - 64) * 0.01, torch.full_like(x, 2.0)], 1)
        out = carry(s, change, torch.tensor([5.0, 0.0]).expand(H, W, 2))
        torch.testing.assert_close(out.d[0, 0, 40, 20:100], 1 + (x[0, 0, 40, 20:100] + 5 - 64) * 0.01, atol=1e-4, rtol=0)
        self.assertTrue(bool((out.d[:, 1:] <= out.d[:, :1].clamp_min(0.02)).all()))


class Verdict(unittest.TestCase):
    def test_a_repaired_rim_counts_although_the_picture_hardly_moves(self):
        self.assertEqual(verdict([4.0, 2.0], [3.0, 1.98]), (4.0, 3.0))

    def test_one_worse_zone_decides(self):
        self.assertEqual(verdict([4.0, 2.0], [3.0, 2.1]), (2.0, 2.1))

    def test_one_zone_is_passed_through(self):
        self.assertEqual(verdict([4.0], [3.5]), (4.0, 3.5))


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class Fit(unittest.TestCase):
    def scene(self):
        torch.manual_seed(0)
        x = torch.arange(W, device="cuda").float().expand(H, W)[None, None]
        distance = x - 64
        alpha = ((distance + 1.5) / 3).clamp(0, 1)
        bg = 0.2 + 0.3 * torch.rand(1, 3, H, W, device="cuda")
        layers = Layers(0.8 * alpha.expand(-1, 3, -1, -1), bg, alpha, torch.cat([torch.ones_like(alpha), torch.zeros_like(alpha)], 1), torch.zeros(1, 12, H, W, device="cuda"), torch.zeros(1, 2, H, W, device="cuda"))
        views = [(torch.rand(3, H, W, device="cuda"), torch.ones(H, W, dtype=torch.bool, device="cuda"), torch.tensor([3.0, 0.5], device="cuda") * i) for i in (-1.0, -0.5, 0.5, 1.0)]
        return layers, views, distance

    def test_no_step_changes_nothing(self):
        s, views, distance = self.scene()
        out, before, after = fit(s, views, distance, steps=0)
        self.assertAlmostEqual(before, after, places=5)
        for k in ("alpha", "bg", "fg", "d"):
            torch.testing.assert_close(getattr(out, k), getattr(s, k), atol=2e-6, rtol=0)

    def test_the_closed_aperture_picture_is_kept_and_only_the_rim_changes(self):
        s, views, distance = self.scene()
        out, _, _ = fit(s, views, distance, steps=6)
        picture = lambda v: v.fg + (1 - v.alpha) * v.bg
        torch.testing.assert_close(picture(out), picture(s), atol=2e-6, rtol=0)
        self.assertGreater(float((out.d - s.d).abs().max()), 1e-3)
        far = (distance.abs() >= 22).expand_as(s.d)
        self.assertTrue(torch.equal(out.d[far], s.d[far]))

    def test_only_the_whole_correction_finds_the_depth_inside_a_tilted_subject(self):
        s, _, distance = self.scene()
        y = torch.arange(H, device="cuda").float()[:, None]
        paint = (0.4 + 0.2 * (distance[0, 0] / 3).sin() + 0.2 * (y / 4).cos()).expand(1, 3, H, W)
        s = replace(s, fg=paint * s.alpha)
        tilt = (0.012 * (distance - 24)).clamp(-0.3, 0.45)
        truth = replace(s, d=torch.cat([s.d[:, :1] + tilt, s.d[:, 1:]], 1))
        unit, ok = torch.tensor([[0.0, 1.0]], device="cuda"), torch.ones(H, W, dtype=torch.bool, device="cuda")
        places = [torch.tensor(p, device="cuda") for p in ((3.0, 0.5), (-3.0, 1.0), (1.0, -3.0), (-2.0, -2.0), (2.0, 3.0))]
        with torch.no_grad():
            views = [(display(render(truth, unit, p[None], fill=True)[0]), ok, p) for p in places]
        inside = (distance > 36) & (distance < 56)
        inside[:, :, :12] = inside[:, :, -12:] = False
        miss = lambda v: float((v.d - truth.d)[:, :1][inside].abs().mean())
        rim, _, _ = fit(s, views, distance, ("front", "back"))
        whole, before, after = fit(s, views, distance, ("front", "back"), whole=True)
        self.assertAlmostEqual(miss(rim), miss(s), places=5)
        self.assertLess(miss(whole), 0.35 * miss(s))
        self.assertLess(after, 0.7 * before)
        picture = lambda v: v.fg + (1 - v.alpha) * v.bg
        torch.testing.assert_close(picture(whole), picture(s), atol=2e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
