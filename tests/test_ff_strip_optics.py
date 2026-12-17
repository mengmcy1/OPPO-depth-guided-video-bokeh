"""Energy and visibility tests for the opaque-strip sensitivity calculation."""

import unittest

import numpy as np

from src.ff_strip_optics import disk_cdf, strip_profile


class StripTests(unittest.TestCase):
    def test_analytic_disk_segment(self):
        x = np.linspace(-2.0, 2.0, 41)
        w = disk_cdf(x, 1.0)
        self.assertEqual(w[0], 0)
        self.assertEqual(w[20], 0.5)
        np.testing.assert_allclose(w + w[::-1], 1)
        self.assertTrue(np.all(np.diff(w) >= 0))
        # Numerical integration of chord lengths is independent of the antiderivative.
        midpoints = (np.arange(200000) + 0.5) / 100000 - 1.0
        weights = np.sqrt(1.0 - midpoints**2)
        counts = np.r_[0, np.cumsum(weights)] / weights.sum()
        np.testing.assert_allclose(w, counts[np.searchsorted(midpoints, x)], atol=2e-8)
        with self.assertRaises(ValueError):
            disk_cdf(x, -1.0)

    def test_unknown_plate_is_invisible_at_zero(self):
        rgb = np.random.default_rng(7).random((3, 61, 3))
        t, frames = strip_profile(rgb, (-5.5, 5.5), 0.0)
        self.assertEqual(t[30], 0.0)
        self.assertEqual(t[24], 1.0)
        for image in frames.values():
            np.testing.assert_array_equal(image, rgb)

    def test_opaque_core_and_hidden_content(self):
        plate = np.zeros((2, 61, 3))
        plate[:, :24] = 1.0
        t, worlds = strip_profile(plate, (-5.5, 5.5), 4.0)
        self.assertEqual(t[30], 0.0)
        self.assertGreater(t[25], 0.3)
        delta = worlds["left"] - worlds["right"]
        self.assertTrue(np.all(delta[:, :25] == 0))
        self.assertTrue(np.all(delta[:, 36:] == 0))
        np.testing.assert_allclose(delta[0, 25:36, 1], t[25:36])

    def test_flat_radiance_is_preserved(self):
        plate = np.full((5, 61, 3), 0.125)
        for r in (0.08, 4.8, 11.3):
            t, worlds = strip_profile(plate, (-5.68, 6.11), r)
            self.assertGreaterEqual(t.min(), 0.0)
            self.assertLessEqual(t.max(), 1.0)
            for image in worlds.values():
                np.testing.assert_allclose(image, plate, atol=2e-15)
