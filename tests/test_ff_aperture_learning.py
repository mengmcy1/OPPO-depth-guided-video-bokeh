"""Verify the label packing, reflected ray directions and support constraints."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.aperture_renderer import aperture_disk
from src.ff_axial_support import limit_core
from src.ff_optical_gs import Layers

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from route3_ff_query.angular_attribution import assign
from route3_ff_query.angular_compose import combine
from route3_ff_query.angular_targets import crop_tensor, label_crop, offsets, pupil_xy
from route3_ff_query.angular_train import selected, visibility_error
from route3_ff_query.static_width import revise


class OpticalCases(unittest.TestCase):
    def test_mixed_layers_preserve_sensor_and_front(self):
        alpha = torch.tensor([[[[0.0, 0.2, 0.8, 1.0]]]])
        rgb = torch.full((1, 3, 1, 4), 0.75)
        depth = torch.cat((0.6 + alpha * 0, alpha * 0), 1)
        gs = torch.ones((1, 12, 1, 4))
        a = Layers(rgb * alpha, rgb, alpha, depth, gs, torch.zeros_like(depth))
        b = Layers(0 * rgb, 0 * rgb, 1 - alpha, depth + 1, -gs, torch.zeros_like(depth))
        for mask in (True, False):
            out = combine(a, b, {"color", "depth", "shape"}, opaque=mask)
            torch.testing.assert_close(out.pinhole(), a.pinhole())
            self.assertIs(out.alpha, a.alpha)
            torch.testing.assert_close(out.d[:, 0], a.d[:, 0])
            torch.testing.assert_close(out.gs[:, :6], a.gs[:, :6])
            self.assertTrue((out.d[:, 0] >= out.d[:, 1]).all())
            self.assertTrue((out.fg <= alpha + 1.0e-6).all())
            torch.testing.assert_close(out.bg[..., 0], a.bg[..., 0])
            torch.testing.assert_close(out.bg[..., -1], b.bg[..., -1])
        torch.testing.assert_close(
            combine(a, b, {"shape"}, opaque=True).gs[:, 6:], (1 - 2 * alpha.square()).expand_as(gs[:, 6:])
        )
        with self.assertRaises(ValueError):
            combine(a, b, {"alpha"})

    def test_rear_and_front_attribution(self):
        self.assertEqual(assign([10.0, 8.0, 13.0, 11.0]), (-3.0, 2.0))
        self.assertEqual(assign([10.0, 10.0, 10.0, 6.0]), (2.0, 2.0))

    def test_relative_visibility_uses_only_known_rays(self):
        pred = torch.tensor([0.1, 0.1, 0.9, 0.9]).reshape(1, 4, 1, 1)
        labels = torch.zeros_like(pred)
        valid = (pred < 0.5).float()
        err = visibility_error(pred, labels, valid, True)
        self.assertEqual(float((err * valid).sum()), 0)
        self.assertTrue(visibility_error(pred, labels, valid, False).min() > 0)
        self.assertTrue(visibility_error(pred, labels, 0 * valid, True).isfinite().all())

    def test_opposites_and_quartiles(self):
        expected = aperture_disk(16, 1.0, device="cpu", dtype=torch.float64).numpy()
        np.testing.assert_allclose(expected, offsets())
        for j in range(265):
            chosen = selected(j)
            self.assertEqual([i // 2 for i in chosen[:4]], list(range(4)))
            self.assertEqual(chosen[4:], [i + 8 for i in chosen[:4]])
            disk = pupil_xy(chosen, 0)
            np.testing.assert_allclose(disk[4:], -disk[:4])

    def test_crop_and_direction_share_rotation(self):
        rng = np.random.default_rng(1223)
        fields = rng.integers(0, 2, (2, 16, 80, 64, 3), dtype="uint8")
        ids = [0, 4, 8, 12]
        with TemporaryDirectory() as d:
            p = Path(d)
            (p / "visibility").mkdir()
            np.save(p / "visibility" / "clip.npy", np.packbits(fields, axis=-2))
            for aug in range(8):
                data = label_crop(p, "clip", (9, 13, 32, aug), ids)
                rgb = crop_tensor(fields[:, ids], 13, 9, 32, aug)
                np.testing.assert_array_equal(data, rgb)
                target = offsets()[ids]
                expected = fields[:, ids, 9:41, 13:45]
                if aug & 1:
                    target[:, 1] *= -1
                    expected = expected[:, :, ::-1]
                if aug & 2:
                    target[:, 0] *= -1
                    expected = expected[:, :, :, ::-1]
                if aug & 4:
                    target = target[:, ::-1]
                    expected = expected.swapaxes(2, 3)
                np.testing.assert_allclose(target, pupil_xy(ids, aug), atol=1.0e-7)
                np.testing.assert_array_equal(expected, data)

    def test_interior_does_not_touch_boundary_or_rear(self):
        a = torch.zeros(1, 1, 32, 32)
        a[:, :, 4:28, 4:28] = 1.0
        rgb = torch.zeros(1, 3, 32, 32)
        d = torch.cat((a, torch.zeros_like(a)), 1)
        z = Layers(rgb, rgb, a, d, torch.ones(1, 12, 32, 32), torch.zeros_like(d))
        for mode in ("opaque", "local"):
            y = limit_core(z, mode)
            self.assertIs(y.d, z.d)
            self.assertIs(y.fg, z.fg)
            self.assertIs(y.alpha, z.alpha)
            torch.testing.assert_close(y.gs[:, 6:], z.gs[:, 6:])
            torch.testing.assert_close(y.gs[:, :5], z.gs[:, :5])
            self.assertEqual(float(y.gs[0, 5, 5, 5]), 1.0)
            self.assertEqual(float(y.gs[0, 5, 16, 16]), -1.0)
        with self.assertRaises(ValueError):
            limit_core(z, "local", 4)
        for name in ("apart", "floor", "anchored", "skin", "rear"):
            variant = revise(z, name)
            self.assertTrue(torch.isfinite(variant.gs).all())
            self.assertTrue(torch.all(variant.gs <= z.gs))
