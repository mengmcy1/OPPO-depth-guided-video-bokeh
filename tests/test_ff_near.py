"""Lens and layer invariants for a separate near occluder."""

import shutil
import tempfile
import unittest

import torch

from src.aperture_renderer import aperture_disk, srgb_to_linear
from src.ff_near import (
    Near,
    NearLayer,
    compare_plates,
    compose,
    integrate_local,
    merge,
    project_near,
)


class NearTests(unittest.TestCase):
    def test_crossing_needs_two_visible_sides(self):
        from src.ff_near import crossing_confidence

        track = torch.zeros(2, 1, 112, 192)
        a = torch.zeros_like(track)
        a[:, :, :, 91:101] = 1
        track[:, :, 10:-10, 18:91] = 1
        one = crossing_confidence(a, track, a * 6)
        self.assertLess(float(one.max()), 1e-6)
        track[:, :, 10:-10, 101:-18] = 1
        both = crossing_confidence(a, track, a * 6)
        self.assertGreater(float(both.max()), 0.7)
        self.assertLessEqual(float(both.max()), 1.0)
        reversed_depth = crossing_confidence(a, track, -a * 6)
        self.assertEqual(float(reversed_depth.max()), 0.0)

    @torch.inference_mode()
    def test_feasible_and_no_candidate(self):
        torch.manual_seed(52)
        im = torch.rand(1, 3, 35, 39)
        d = torch.zeros_like(im[:, :1])
        net = NearLayer().eval()
        est = net(im, d, d - 3)
        self.assertEqual(float(est.opacity.max()), 0.0)
        color = srgb_to_linear(im)
        self.assertLess(float(est.premultiplied.abs().max()), 1e-6)
        torch.testing.assert_close(est.sharp, color, atol=1e-6, rtol=0)
        d[:, :, 9:25, 9:25] = 4.0
        est = net(im, d * 0, d)
        self.assertGreater(float(est.opacity.amax()), 0.9)
        self.assertGreaterEqual(float(est.premultiplied.amin()), -1.0e-6)
        self.assertLessEqual(float((est.premultiplied - est.opacity).amax()), 1.0e-6)
        torch.testing.assert_close(merge(est.premultiplied, est.opacity, est.sharp), color, atol=1.0e-6, rtol=0)
        y, w = compose(est, est.premultiplied, est.opacity * 0, im)
        self.assertEqual(float(w.max()), 0.0)
        torch.testing.assert_close(y, im, atol=0, rtol=0)

    @torch.inference_mode()
    def test_constant_and_reciprocal_grid(self):
        im = torch.zeros(2, 4, 19, 24)
        im[:, :3] = 0.75
        im[:, 3:, 6:13, 9:15] = 1.0
        samples = aperture_disk(32, 1.0, device="cpu", dtype=torch.float32)
        r = torch.full_like(im[:, :1], 3.0)
        out = integrate_local(im, r, samples)
        expected = integrate_local(im, r, -samples)
        torch.testing.assert_close(out[:, :3], im[:, :3])
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(out[:, 3:].sum(), im[:, 3:].sum())
        torch.testing.assert_close(integrate_local(im, r * 0, samples), im)

    @torch.inference_mode()
    def test_no_evidence_keeps_original(self):
        a = torch.ones(1, 1, 36, 36)
        rgb = torch.full((1, 3, 36, 36), 0.75)
        p = Near(a, rgb, rgb, rgb, a * 3, a, a)
        baseline = torch.full_like(rgb, 0.51)
        opts = compare_plates(
            p,
            (rgb * 0.4, a * 0.5),
            a * 0,
            a * 3,
            baseline,
            aperture_disk(8, 1, device="cpu", dtype=torch.float32),
            measured=True,
        )
        for name in ("central", "visible", "focused"):
            torch.testing.assert_close(opts[name], baseline, atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available() and shutil.which("nvcc"), "CUDA and compiler required")
    @torch.inference_mode()
    def test_projected_partial_coverage(self):
        from src.ff_small_splat import SmallSplat

        a = torch.zeros((1, 1, 36, 48), device="cuda")
        rgb = torch.empty((1, 3, 36, 48), device="cuda")
        rgb[:, 0], rgb[:, 1], rgb[:, 2] = 0.2, 0.4, 0.7
        in_range = torch.full_like(a, 4.0)
        disk = aperture_disk(32, 1.0, device="cuda", dtype=torch.float32)
        with tempfile.TemporaryDirectory() as tmp:
            splat = SmallSplat(tmp)
            for ratio in (0.0, 0.3, 0.8, 1.0):
                a[:, :, 8:-8, 17:-17] = ratio
                layer = Near(a, rgb * a, rgb, rgb, in_range, a, a)
                pm, opacity = project_near(layer, disk, splat)
                torch.testing.assert_close(pm, opacity * rgb, atol=2e-6, rtol=1.0e-5)
                self.assertAlmostEqual(float(opacity[:, :, 16:20, 23:25].mean()), ratio, delta=0.065)
                self.assertEqual(float(opacity[:, :, :, :10].abs().max()), 0.0)
            self.assertEqual(splat.fallbacks, 0)
