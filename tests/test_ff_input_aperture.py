"""Input-lens units, endpoint handling and invariance checks."""

import unittest

import numpy as np
import torch

from src.ff_input_aperture import (
    InputAperture,
    distribution,
    estimate,
    patches,
    scale,
    variance,
)


class ApertureTests(unittest.TestCase):
    def test_variance_units(self):
        x = torch.tensor([0.0, 0.1, 0.55, 0.9, 1.0])
        q = distribution(x)
        torch.testing.assert_close(q.sum(1), torch.ones_like(x))
        torch.testing.assert_close(variance(q.log()), torch.tensor([0.0, 0.01, 0.305, 0.81, 1.0]))
        self.assertAlmostEqual(scale(0.36), 0.8)
        self.assertEqual(scale(0), 1.0)
        self.assertEqual(scale(1), 0.0)
        for f in [float("nan"), 1.01, -0.01]:
            with self.assertRaises(ValueError):
                scale(f)

    def test_native_units(self):
        rgb = np.zeros((226, 340, 3), "uint8")
        rgb[:, :, 0] = 255
        mask = np.zeros((226, 340), bool)
        q = np.full(mask.shape, 102, "uint8")
        mask[1, 114] = True
        x = patches(rgb, mask, q, 0.2, 16)
        self.assertEqual(x.shape, (6, 5, 112, 112))
        np.testing.assert_allclose(x[:, 4], 3.2)
        self.assertEqual(x[1, 3, 0, 0], 1)
        self.assertEqual(x[:, 3].sum(), 1)
        self.assertTrue((x[:, 0] == 1.0).all())
        self.assertEqual(int(q.max()), 102)
        with self.assertRaises(ValueError):
            patches(rgb, mask, q, 0.2, 0.0)

    def test_sample_pooling(self):
        x = torch.rand(4, 5, 24, 24)
        net = InputAperture(False).eval()
        before = net(x)
        x[:, 3:] = 20.0
        torch.testing.assert_close(before, net(x), atol=0, rtol=0)
        v = estimate(net, [x.numpy(), x.numpy()])
        self.assertEqual(v["per_frame"][0], v["per_frame"][1])
        self.assertAlmostEqual(v["remaining"] ** 2 + v["ratio"] ** 2, 1.0)
        with self.assertRaises(ValueError):
            estimate(net, [])

    def test_coverage_weighted_median(self):
        from src.ff_input_aperture import boundary_median

        values = np.array([0.8, 0.2, 0.9, 0.95])
        self.assertEqual(boundary_median(values, np.array([0.0, 0.5, 0.02, 1.0])), 0.2)
        self.assertEqual(boundary_median(values, np.zeros_like(values)), float(np.median(values)))
        self.assertEqual(boundary_median(values, np.ones_like(values)), float(np.median(values)))

    def test_automatic_and_requested_stops(self):
        from argparse import Namespace
        from pathlib import Path

        from scripts.route3_ff_motion.input_aperture import check, processed_stop

        self.assertAlmostEqual(processed_stop(1.4, 0.36), 1.75)
        self.assertEqual(processed_stop(1.4, 0.0), 1.4)
        self.assertTrue(np.isinf(processed_stop(1.4, 1.0)))
        bad = ["1.01", "-0.1", "nan", "infinity", ""]
        opt = Namespace(
            input_aperture_ratio="0.75", rack_focus=None, geometry="local", aperture_weights=None, f_number=1.4
        )
        check(opt)
        self.assertEqual(opt.input_aperture_ratio, 0.75)
        for s in bad:
            opt.input_aperture_ratio = s
            with self.assertRaises(ValueError):
                check(opt)
        opt.input_aperture_ratio = "auto"
        opt.aperture_weights = Path(__file__)
        check(opt)
        opt.rack_focus = [2, 8]
        with self.assertRaises(ValueError):
            check(opt)

    def test_discontinuity(self):
        from src.ff_input_aperture import discontinuity

        signed = np.full((5, 9), -8, dtype="f")
        mask = np.zeros_like(signed, dtype=bool)
        np.testing.assert_array_equal(discontinuity(signed, mask, 2), 0)
        signed[:, 5:] = 3
        weight = discontinuity(signed, mask, 1)
        np.testing.assert_array_equal(weight[:, 4:6], 1.0)
        np.testing.assert_array_equal(weight[:, 0:4], 0.0)
        np.testing.assert_array_equal(weight[:, 6:], 0.0)
        with self.assertRaises(ValueError):
            discontinuity(signed, mask, -1)

    def test_edge_blend_uses_linear_light(self):
        from src.ff_input_aperture import dual

        x = np.zeros((5, 13, 3), dtype="uint8")
        full = x + 255
        corr = x + 73
        g = np.ones((5, 13), dtype="f")
        np.testing.assert_array_equal(dual(x, full, corr, 0.5, g), 188)
        np.testing.assert_array_equal(dual(x, full, corr, 0.5, g * 0), corr)
        np.testing.assert_array_equal(dual(x, full, full, 0.0, g), full)
        np.testing.assert_array_equal(dual(x, full, x, 1.0, g), x)

    def test_edge_blend_support_and_endpoints(self):
        from scripts.route3_ff_motion.input_aperture import edge_radius, fuse_edges

        z = np.zeros((2, 7, 10), dtype="uint8")
        m = z.astype(bool)
        f = np.full(2, 0.5)
        state = {"used": 0.5}
        self.assertEqual(edge_radius(state, z, f, m, 16, None, 1.4), 8)
        self.assertEqual(edge_radius(state, z, f, m, 16, {"applied_px": 6}, 2.8), 3)
        self.assertIsNone(edge_radius(state, z, f, m, 16, None, np.inf))
        self.assertIsNone(edge_radius(state, z, f, ~m, 16, None, 1.4))
        for v in (0, 1):
            self.assertIsNone(edge_radius({"used": v}, z, f, m, 16, None, 1.4))
        img = np.full((7, 10, 3), 255, dtype="uint8")
        comp = img - 61
        state["edge_radius_px"] = 1
        y = fuse_edges(img * 0, img, comp, z[0].astype("f"), 0.5, m[0], 16, 1.4, state)
        np.testing.assert_array_equal(y, comp)

    def test_local_control_does_not_reorder_focus_sides(self):
        from src.ff_input_aperture import adjusted, single

        q = np.linspace(0, 1, 33, dtype="f").reshape(3, 11)
        before = q.copy()
        g = np.linspace(1, 0, 33, dtype="f").reshape(q.shape)
        zh = adjusted(q, 0.5, 0.75, g)
        self.assertTrue(np.all(np.sign(zh - 0.5) == np.sign(q - 0.5)))
        self.assertEqual(zh[0, 0], 0)
        self.assertEqual(zh[-1, -1], 0.75)
        np.testing.assert_array_equal(adjusted(q, 0.5, 0, g), q)
        np.testing.assert_array_equal(q, before)
        img = np.zeros((3, 11, 3), dtype="uint8")
        np.testing.assert_array_equal(single(img + 255, img, 0.5, g * 0), img)
        np.testing.assert_array_equal(single(img + 255, img, 0.5, g * 0 + 1), img + 188)
        with self.assertRaises(ValueError):
            adjusted(q, 0.5, 0.75, -g)

    def test_aperture_transfer_is_rotation_invariant(self):
        from scripts.route3_ff_motion.input_aperture_pupil import N, objective, polar

        z = polar()
        f = objective(0.5, np.sqrt(0.75))
        other = z.copy()
        other[N // 2 :] += 0.37
        self.assertAlmostEqual(f(z)[0], f(other)[0], places=10)
        eps = 1.0e-6
        for k in (0, N // 2 + 1):
            delta = np.zeros_like(z)
            delta[k] = eps
            self.assertAlmostEqual(f(z)[1][k], (f(z + delta)[0] - f(z - delta)[0]) / (2 * eps), places=6)
