"""Local invariants of the untracked rock diagnostic, independent of video data."""
import os
import unittest

import cv2
import numpy as np
import torch

from route3_ff_query.halo_report import contrast
from route3_ff_query.halo_strength import KERNELS, common_region, fit
from route3_ff_query.halo_trace import disk, rgb, spatial_masks, trace
from src.ff_gs_scene import Sheet
from src.ff_optical_gs import bounded_sheet


class Inspection(unittest.TestCase):
    def test_uniform_added_brightness_cancels(self):
        v = {"outer": {"normal": 144}, "away": {"normal": 119}}
        ref = {"outer": {"atb": 132}, "away": {"atb": 107}}
        self.assertEqual(contrast(v, ref), 0)
        v["outer"]["normal"] += 9
        self.assertEqual(contrast(v, ref), 9)

    def test_strength_uses_common_pixels_and_recovers_known_disk(self):
        track = np.zeros((720, 1280), bool)
        track[200:500, 300:800] = True
        field = np.ones((576, 1024), dtype="f")
        other = field.copy()
        other[:, :88] = -1
        outside, region = common_region(track, {"vda": field, "dpL": other})
        self.assertTrue(outside[40, 47])
        self.assertFalse(region[:, :88].any())
        self.assertFalse(region[254, 340])
        raw = np.random.default_rng(6).uniform(0, 255, (576, 1024)).astype("f")
        result = fit(raw, {"input": raw, "blur": cv2.filter2D(raw, -1, KERNELS[12])}, region, 6)
        self.assertEqual(result, {"input": [0., 0.], "blur": [6., 6.]})

    def test_provenance_excludes_target_strip(self):
        edge = np.full(576, 195)
        tag, masks, _, _ = spatial_masks((576, 1024), edge, np.s_[365:545, 38:298])
        self.assertEqual(masks["outer"].sum(), 344)
        self.assertFalse(tag[:, 365:545, 38:298][:, masks["outer"]].any())
        self.assertTrue(tag[:, 365:545, 38:298][:, masks["near"]].all())

    @unittest.skipUnless(os.environ.get("OPPO_TEST_GS_CUDA") == "1", "requires gsplat and one selected GPU")
    @torch.inference_mode()
    def test_fallback_on_constant_step(self):
        n = 96
        a = (torch.arange(n, device="cuda").expand(n, n) < n//2).float()
        texture = (.085 + .52 * a).expand(3, n, n).contiguous()
        source = np.repeat(a.cpu().numpy()[None], 3, axis=0)
        params = a.new_zeros((6, n, n))
        params[5] = -1
        for gap in (0., 12.):
            d = 1 - (1-a)*(gap/20.)
            x, _, _, alpha, cov = bounded_sheet(d, params)
            views, weights = trace(Sheet(x, cov, alpha, texture, d), 20., 20., disk(32), np.s_[:, :], source)
            outer = np.s_[27:65, 51:55]
            expected = rgb(texture)[outer]
            if not gap:
                np.testing.assert_array_equal(views["normal"][outer], expected)
            else:
                self.assertGreater(views["normal"][outer].mean() - expected.mean(), 20)
                self.assertGreater(weights["miss_rock"][outer].mean(), .1)
                self.assertLess(weights["hit_rock"][outer].max(), .001)
                np.testing.assert_array_equal(views["redirect"][outer], expected)
