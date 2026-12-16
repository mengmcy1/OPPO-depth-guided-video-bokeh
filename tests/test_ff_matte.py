import argparse
import unittest

import numpy as np
import torch

from scripts.route3_ff_video import track_options
from src.ff_matte import apply_silhouette, estimate_silhouette


class TrackedFocusTest(unittest.TestCase):
    def args(self, **kwargs):
        settings = {
            "track_sam": None,
            "track_file": None,
            "focus_m": None,
            "natural_subject": False,
            "subject_coc": None,
            "extend_background": None,
            "soft_silhouette": None,
            "smooth": None,
            "center_blend": None,
            "gate": False,
            "relative_focus": False,
            "rear_gate": None,
        }
        settings.update(kwargs)
        args = argparse.Namespace(**settings)
        track_options(argparse.ArgumentParser(), args)
        return args

    def test_autofocus_defaults_and_opt_out(self):
        for opts in ({"track_file": "track.npz"}, {"track_sam": "tracker.pt"}):
            c = self.args(**opts)
            self.assertEqual((c.subject_coc, c.smooth), (0.5, 1))
            self.assertTrue(c.soft_silhouette and c.extend_background)
            b = self.args(**opts, soft_silhouette=False)
            self.assertEqual(b.smooth, 3)
            self.assertEqual(b.subject_coc, 0.5)
            self.assertTrue(b.extend_background)
            self.assertFalse(b.soft_silhouette)
            a = self.args(**opts, natural_subject=True)
            self.assertIsNone(a.subject_coc)
            self.assertFalse(a.soft_silhouette)
            self.assertEqual(a.smooth, 3)
            self.assertEqual(self.args(**opts, subject_coc=0.3).subject_coc, 0.3)
        for a in (self.args(), self.args(track_file="track.npz", focus_m=5.0)):
            self.assertIsNone(a.subject_coc)
            self.assertFalse(a.extend_background)
            self.assertFalse(a.soft_silhouette)
            self.assertEqual(a.smooth, 3)

    def test_custom_compositors_and_explicit_filter(self):
        for option in (
            {"center_blend": "head.pt"},
            {"rear_gate": "gate.pt"},
            {"gate": True},
            {"relative_focus": True},
            {"extend_background": False},
        ):
            args = self.args(track_file="track.npz", **option)
            self.assertFalse(args.soft_silhouette)
            self.assertEqual(args.smooth, 3)
        self.assertEqual(self.args(track_file="track.npz", smooth=5).smooth, 5)
        self.assertEqual(self.args(track_file="track.npz", soft_silhouette=False, smooth=1).smooth, 1)

    @staticmethod
    def planes():
        fg = np.array([0.05, 0.05, 0.15], np.float32)
        bg = np.array([0.90, 0.65, 0.5], np.float32)
        mask = np.zeros((32, 48), bool)
        mask[:, :24] = True
        z = np.where(mask, 3.0, 9.0).astype("f")
        t = (~mask).astype("f")
        t[:, 23:25] = [0.25, 0.75]
        rgb = fg + (bg - fg) * t[..., None]
        return mask, rgb, z, t

    def test_background_order_and_focus(self):
        mask, rgb, z, _t = self.planes()
        self.assertIsNone(estimate_silhouette(rgb, mask, z, 3.0, 8.0, 60.0, 0.5))
        self.assertIsNone(estimate_silhouette(rgb, mask, z, 3.0, 3.0, 0.0, 0.5))
        self.assertIsNone(estimate_silhouette(rgb, mask & False, z, 3.0, 3.0, 60.0, 0.5))
        for depth in (np.minimum(z, 3.0), np.ones_like(z)):
            m = estimate_silhouette(rgb, mask, depth, 3.0, 3.0, 60.0, 0.5)
            self.assertFalse(m.confidence.any())

    def test_small_parallax_and_ambiguous_donors(self):
        mask, rgb, z, _ = self.planes()
        for colours, depth in [(rgb, np.minimum(z, 3.2)), (rgb * 0 + 0.5, z)]:
            matte = estimate_silhouette(colours, mask, depth, 3.0, 3.0, 60.0, 0.5)
            self.assertFalse(matte.confidence.any())
            self.assertTrue(matte.support.any())

    def test_coverage_and_zero_offset(self):
        mask, rgb, z, t = self.planes()
        m = estimate_silhouette(rgb, mask, z, 3.0, 3.0, 60.0, 0.5)
        np.testing.assert_allclose(m.transmittance[:, 23:25, 0], t[:, 23:25], atol=0.002)
        self.assertTrue((m.confidence[:, 23:25] > 0.99).all())
        self.assertTrue((m.confidence[:, :20] == 0).all())
        self.assertTrue((m.foreground >= 0).all())
        self.assertTrue((m.foreground + m.transmittance <= 1.0).all())
        b = torch.zeros((2, *rgb.shape))
        x = torch.as_tensor(rgb).expand_as(b)
        gate = torch.tensor([0.0, 1.0]).view(2, 1, 1, 1)
        y = apply_silhouette(x, b, gate, m)
        self.assertTrue(torch.equal(y[0], x[0]))
        self.assertTrue(torch.equal(y[1, :, :20], x[1, :, :20]))
        self.assertTrue((y[1, :, 23:25] < x[1, :, 23:25]).all())
        self.assertIs(apply_silhouette(x, b, gate, None), x)


if __name__ == "__main__":
    unittest.main()
