"""Coverage and the optional forward-only foreground rasterizer."""

import shutil
import tempfile
import unittest
from dataclasses import replace

import numpy as np
import torch

from src.aperture_renderer import GaussianScene
from src.ff_coverage_splat import assign, child_opacity, split, unmix
from src.ff_small_splat import SmallSplat
from src.ovg_optics import raster


class CoverageTest(unittest.TestCase):
    def test_constrained_colours(self):
        rng = np.random.default_rng(476)
        rgb, fg, bg = rng.random((3, 17, 21, 3), dtype="f")
        a = rng.random((17, 21), dtype="f")
        a[:2] = np.array([[0], [1]])
        front, back = unmix(rgb, a, fg, bg)
        self.assertGreaterEqual(min(front.min(), back.min()), 0)
        self.assertLessEqual(max(front.max(), back.max()), 1)
        np.testing.assert_allclose(a[..., None] * front + (1 - a[..., None]) * back, rgb, atol=2.0e-7)

    def test_ordered_step_and_constant(self):
        r = np.zeros((42, 60), "f")
        img = np.full((*r.shape, 3), 0.1, "f")
        self.assertFalse(split(img, r).use.any())
        r[:, :30] = 4.0
        img[:, :30] = 0.9
        img[:, 29] = 0.7
        img[:, 30] = 0.3
        layers = split(img, r)
        self.assertTrue(layers.use[20, 29:31].all())
        np.testing.assert_allclose(layers.coverage[20, 29:31], [0.75, 0.25], atol=0.01)
        fields = {
            "z": 1 / (1 + r / 4),
            "z2": np.ones_like(r) * 1.5,
            "rear": img.copy(),
            "K": np.eye(3, dtype="f"),
            "tears": np.zeros((4, *r.shape), bool),
        }
        _, result, o, edited = assign(layers, img, img, fields, 1.0, 4.0)
        self.assertTrue((result["z"] <= result["z2"]).all())
        self.assertTrue(edited[22, 29:31].all())
        np.testing.assert_array_equal(o[~edited], np.float32(0.999))
        self.assertFalse(fields["tears"].any())
        a = child_opacity(np.linspace(0.01, 0.99, 180), 1.0)
        self.assertTrue((np.diff(a) >= 0).all())
        self.assertTrue((a <= 0.999).all())


@unittest.skipUnless(torch.cuda.is_available() and shutil.which("nvcc"), "CUDA and nvcc required")
class SmallSplatTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as cache:
            cls.impl = SmallSplat(cache)
        cls.K = torch.tensor([[32.0, 0.0, 3.5], [0.0, 32.0, 3.5], [0.0, 0.0, 1.0]], device="cuda")
        cls.offsets = torch.zeros((2, 2), device="cuda")
        cls.offsets[1] = 0.008

    def scene(self, n, channels=3):
        means = self.K.new_zeros((n, 3))
        means[:, 2] = torch.arange(n, device="cuda").remainder(5) * 0.01 + 1
        colours = (torch.arange(n * channels, device="cuda") % 17 / 17).reshape(n, channels)
        return GaussianScene(
            means,
            self.K.new_tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
            self.K.new_tensor([[0.005, 0.005, 0.00005]]).repeat(n, 1),
            self.K.new_full((n,), 0.03),
            colours,
            torch.zeros(n, device="cuda", dtype=torch.long),
        )

    @torch.inference_mode()
    def check_pair(self, scene, unsupported=False):
        args = (scene, self.K, 1.7, self.offsets, 7, 7)
        calls = self.impl.fallbacks
        expected = raster(*args, return_alpha=True)
        result = self.impl(*args, return_alpha=True)
        self.assertEqual(self.impl.fallbacks, calls + int(unsupported))
        for x, y in zip(expected, result, strict=True):
            torch.testing.assert_close(x, y, atol=3.0e-6, rtol=1.0e-5)

    @torch.inference_mode()
    def test_subdivision(self):
        from src.ovg_connected_depth import subdivide

        rng = np.random.default_rng(503)
        for h, w in ((1, 1), (2, 3), (16, 17), (47, 64)):
            for frac in (0.0, 0.25, 1.0):
                z = self.K.new_tensor(rng.uniform(0.2, 15, (h, w)))
                z[:, 1::3] = 1
                tears = rng.random((4, h, w)) < frac
                fine = self.impl.subdivide(z, tears)
                base = 1 / subdivide(z.reciprocal().cpu().numpy(), tears)[0]
                base[..., 2, 2] = z.cpu().numpy()
                ref = base.transpose(0, 2, 1, 3).reshape(5 * h, 5 * w)
                np.testing.assert_array_equal(fine.cpu().numpy(), ref)

    def test_ties_and_overflow(self):
        for n in (1, 32, 33, 96, 97, 256, 257):
            with self.subTest(count=n):
                self.check_pair(self.scene(n, 8 if n % 2 else 3), n > 256)

    @torch.inference_mode()
    def test_compact_prefix_pages_and_pool_exhaustion(self):
        with tempfile.TemporaryDirectory() as cache:
            compact = SmallSplat(cache, compact=True)
        for count, width in (
            (1, 1),
            (32, 1),
            (33, 1),
            (64, 1),
            (65, 1),
            (96, 1),
            (97, 1),
            (256, 1),
            (257, 1),
            (34, 7),
            (80, 7),
        ):
            with self.subTest(hits=count, width=width):
                scene = self.scene(width * width * count, channels=8 if count % 2 else 3)
                y, x = torch.meshgrid(
                    torch.arange(width, device="cuda"), torch.arange(width, device="cuda"), indexing="ij"
                )
                uv = torch.stack([x, y], -1).reshape(-1, 2).repeat_interleave(count, dim=0)
                scene.means[:, :2] = (uv + 0.5 - 3.5) * scene.means[:, 2:3] / 32
                args = (scene, self.K, 1.7, self.offsets, 7, 7)
                expected = self.impl(*args, return_alpha=True)
                result = compact(*args, return_alpha=True)
                for a, b in zip(expected, result, strict=True):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertEqual(compact.fallbacks, 1)
        self.assertEqual(compact.dense_retries, 2)

    def test_wide_and_rotated(self):
        gs = self.scene(5)
        gs.scales[0] = 0.09
        gs.means[0, 0] = -0.2
        self.check_pair(gs, True)
        gs = self.scene(1)
        gs.quats[0] = self.K.new_tensor([0.0, 0.0, 0.0, 1.0])
        self.check_pair(gs, True)

    def test_invalid_buffers_and_autograd(self):
        s = self.scene(3)
        with self.assertRaises(RuntimeError):
            self.impl(s, self.K, 1.7, self.offsets, 7, 7, return_alpha=True)
        with torch.inference_mode(), self.assertRaises(ValueError):
            self.impl(replace(s, scales=s.scales[:-1]), self.K, 1.7, self.offsets, 7, 7, return_alpha=True)
