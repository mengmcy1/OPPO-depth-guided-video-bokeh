import unittest

import numpy as np
import torch

from src.ff_detail import crop_scale_intrinsics, lift, output_shape
from src.ff_radiance import CenterBlend, RearGate, coefficient, scene_statistics
from src.ff_splat import in_focus
from src.ff_surface import SurfaceCorrection, pair_loss
from src.ff_windows import bridge_fraction, bridge_ranges, merge_windows, reconcile


class OpticalTest(unittest.TestCase):
    def test_zero_correction_recovers_layers(self):
        x = torch.randn(2, 20, 48, 48)
        x[:, 17] = torch.rand(2, 48, 48) + 1
        x[:, 19] = torch.rand(2, 48, 48)
        x[:, 16] = 1 / (1 / x[:, 17] + x[:, 18].sigmoid() * x[:, 19])
        model = SurfaceCorrection()
        y = model(x)
        torch.testing.assert_close(y["front"], x[:, 16])
        torch.testing.assert_close(y["rear"], x[:, 17])
        self.assertTrue((y["rear"] >= y["front"]).all())
        truth = torch.zeros(2, 8, 48, 48)
        truth[:, :4] = 1.0
        truth[:, 6, 12:22] = 1.0
        absent = torch.full((48, 48), -1)
        loss = pair_loss(y, truth, absent, torch.ones(2, 2), 711.0, True)
        self.assertEqual(float(loss[-2]), 0.0)
        self.assertEqual(float(loss[-1]), 0.0)
        loss[0].backward()
        self.assertTrue(torch.isfinite(model.out[-1].weight.grad).all())

    def test_focus_radius_and_scale(self):
        depths = torch.tensor([1.0, 2.0, 4.0])
        torch.testing.assert_close(in_focus(depths, 2.0, 2.0), torch.tensor([0.0, 1.0, 0.5]))
        torch.testing.assert_close(in_focus(depths, 2.0, 2.0), in_focus(depths * 3, 6.0, 6.0))

    def test_shared_rgb_coefficient(self):
        x = torch.rand((2, 16, 24, 24))
        lo, hi = x[:, :3], x[:, 3:6]
        torch.testing.assert_close(coefficient(lo, hi, 0.75 * lo + 0.25 * hi), torch.full_like(lo[:, :1], 0.25))
        self.assertFalse(bool(coefficient(lo, lo, hi).any()))
        y, alpha = RearGate()(x)
        torch.testing.assert_close(y, lo + alpha * (hi - lo))
        model = CenterBlend(True).eval()
        y1, _ = model(x)
        y2, _ = model(x, scene_statistics(x[:, 12:15]))
        torch.testing.assert_close(y1, y2)
        self.assertTrue(((y1 >= torch.minimum(hi, x[:, 6:9])) & (y1 <= torch.maximum(hi, x[:, 6:9]))).all())

    def test_windows_do_not_mix_time(self):
        def fields(z):
            a = np.full((1, 1), float(z), np.float32)
            return {"z": a, "z2": a * 2, "base": a, "tears": a > 1, "K": a, "rear": a, "prob": a}

        ranges = [(0, 11), (11, 22), (22, 25)]
        extra = list(bridge_ranges(ranges, 11))
        self.assertEqual(extra, [(5, 16, 11), (16, 25, 22)])
        windows = [(a, b, None) for a, b in ranges] + extra

        def sample():
            for a, b, seam in sorted(windows):
                row = {"start": a, "end": b}
                if seam:
                    row["seam"] = seam
                for i in range(a, b):
                    yield row, i, i, fields(2 if seam else 1)

        packed = list(merge_windows(sample()))
        self.assertEqual([(i, rgb) for i, rgb, _ in packed], [(i, i) for i in range(25)])
        self.assertEqual(float(packed[0][2]["z"].item()), 1.0)
        self.assertGreater(float(packed[10][2]["z"].item()), 1.9)
        self.assertGreater(bridge_fraction(11, 5, 16, 11), bridge_fraction(15, 5, 16, 11))
        out = reconcile(fields(1), fields(2), 0.5)
        self.assertAlmostEqual(float(out["z"].item()), 4 / 3, places=6)
        self.assertGreaterEqual(out["z2"].item(), out["z"].item())

    def test_rectangular_lift(self):
        roi = (0, 2, 8, 4)
        shape = output_shape(roi, 16)
        self.assertEqual(shape, (16, 8))
        k = np.array([[12.0, 0, 4], [0, 12.0, 4], [0, 0, 1.0]], np.float32)
        np.testing.assert_allclose(crop_scale_intrinsics(k, roi, shape), [[24, 0, 8], [0, 24, 4], [0, 0, 1]])
        low = np.zeros((8, 8, 3), np.float32)
        z = np.full((8, 8), 2.0, np.float32)
        raw = np.full((8, 16, 3), 200, np.uint8)
        sample = {"K": k, "z": z, "z2": z * 2, "prob": z * 0, "rear": low, "tears": np.zeros((4, 8, 8), bool)}
        rgb, new = lift(raw, low, sample, roi, shape, "cpu")
        np.testing.assert_allclose(new["rear"], rgb)
        np.testing.assert_allclose(new["z"], 2.0)
        np.testing.assert_allclose(new["z2"], 4.0)
        self.assertFalse(new["tears"].any())


if __name__ == "__main__":
    unittest.main()
