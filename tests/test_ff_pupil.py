import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.aperture_renderer import aperture_disk
from src.ff_pupil import prefilter, rim_protection, step_backing, supported_protection
from src.ff_splat import LayeredFrame, integrate


class PupilTest(unittest.TestCase):
    def test_filter_preserves_focus_and_rejects_cross_surface_taps(self):
        rgb = torch.zeros((12, 28, 3))
        rgb[:, 14:] = 1
        radius = torch.full(rgb.shape[:2], 12.0)
        radius[:, 14:] = -12
        torch.testing.assert_close(prefilter(rgb, radius, 32), rgb)
        step = torch.arange(28)[None, :, None] % 2
        alternating = step.expand_as(rgb).float()
        radius[:5] = 0
        smooth = prefilter(alternating, radius, 32)
        self.assertTrue(torch.equal(smooth[:5], alternating[:5]))
        self.assertLess(smooth[8, 4:10].std().item(), 0.04)
        self.assertIs(prefilter(alternating, radius, 1), alternating)

    def test_background_only_behind_untracked_step(self):
        z = np.ones((64, 80), "f")
        z[:, 40:] = 4
        z[:, 39] = 2
        mask = np.zeros_like(z, dtype=bool)
        mask[:12, :] = True
        rgb = np.zeros((*z.shape, 3), "f")
        rgb[:, :40, 0] = 0.8
        rgb[:, 40:, 1] = 0.5
        fields = {"z": z, "z2": z.copy(), "rear": rgb.copy(), "tears": np.zeros((4, *z.shape), bool)}
        col, new, audit = step_backing(rgb, fields, mask, 1.0, 16.0, resolve=True)
        self.assertGreater(audit["front"], 0)
        np.testing.assert_allclose(new["rear"][40, 38], [0, 0.5, 0], atol=1e-6)
        self.assertAlmostEqual(float(new["z"][40, 39]), 1.0, places=5)
        self.assertAlmostEqual(float(new["z2"][40, 38]), 4.0, places=5)
        self.assertTrue((new["z2"] >= new["z"]).all())
        self.assertTrue(np.isfinite(new["z2"]).all())
        np.testing.assert_array_equal(new["z"][mask], z[mask])
        np.testing.assert_array_equal(col[mask], rgb[mask])
        np.testing.assert_array_equal(new["rear"][mask], rgb[mask])
        np.testing.assert_array_equal(fields["rear"], rgb)
        self.assertFalse(fields["tears"].any())
        self.assertTrue(new["tears"].any())
        uniform = dict(fields, z=np.ones_like(z))
        self.assertIs(step_backing(rgb, uniform, mask, 1.0, 16.0)[1], uniform)

    def test_untracked_texture_and_large_pupil_do_not_activate_relaxation(self):
        mask = np.zeros((48, 60), bool)
        mask[:, 20:] = True
        y = np.full(mask.shape, 148.0, "f")
        y[:, 1:20:2] = 0
        d, k = rim_protection(y, mask)
        self.assertEqual(d[20, 20], 1.0)
        self.assertEqual(k[20, 20], 0.0)
        z = np.full_like(y, -4)
        self.assertEqual(supported_protection(k, z)[20, 20], 0.0)
        z[20, 16] = -12
        self.assertEqual(supported_protection(k, z)[20, 20], 1.0)
        self.assertEqual(supported_protection(k, np.abs(z))[20, 20], 1.0)
        y[:, 21::2] = 0
        self.assertEqual(rim_protection(y, mask)[1][20, 20], 1.0)
        self.assertEqual(rim_protection(y, ~np.ones_like(mask))[1].min(), 1.0)

    def test_same_disk_in_uneven_batches(self):
        z = torch.ones((3, 3))
        rgb = torch.full((*z.shape, 3), 0.2)
        k = torch.eye(3)
        scene = LayeredFrame(None, None, rgb, z, 2 * z, rgb, k)

        def raster(scene, k, focus, offsets, *args, return_alpha=False, **kwargs):
            values = rgb[None] + offsets[:, 0, None, None, None] * 4
            if return_alpha:
                return values * 0.7, torch.full_like(values[..., 0], 0.7)
            return values * 2

        offsets = aperture_disk(25, 0.025 / 1.4, device=k.device, dtype=k.dtype)
        with patch("src.ff_splat.raster", raster):
            ref = integrate(scene, 1.0, 1.4, 25)["layers"]
            splits = sum(
                integrate(scene, 1.0, 1.4, len(o), pupil_offsets=o)["layers"] * (len(o) / 25)
                for o in offsets.split(8)
            )
            torch.testing.assert_close(splits, ref)
            with self.assertRaises(ValueError):
                integrate(scene, 1.0, 1.4, 24, pupil_offsets=offsets)


if __name__ == "__main__":
    unittest.main()
