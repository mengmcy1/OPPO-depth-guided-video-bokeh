"""A per-frame additive shift of all surfaces must not become a focus pull."""

import unittest

import numpy as np

from src.ff_relative_lens import (
    conservative_profile,
    dominates,
    guarded_profile,
    relative_gap,
)
from src.ff_video_priors import focus_curve, lens_profile


def clip():
    q = np.full((7, 30, 40), 70, dtype=np.uint8)
    m = np.zeros(q.shape, bool)
    m[:, 5:23, 8:24] = True
    q[m] = 120
    return q, m


class ShiftTest(unittest.TestCase):
    def test_weighted_median(self):
        rng = np.random.default_rng(27)
        for n in (1, 5, 12):
            q = rng.integers(0, 256, (n, 19, 23), dtype="u1")
            m = rng.random(q.shape) < 0.4
            p = focus_curve(q, m)
            expected = (p[:, None, None] - q / 255.0)[~m]
            keep = expected[expected > 0]
            actual, count = relative_gap(q, p, m)
            self.assertEqual(count, len(keep))
            self.assertAlmostEqual(actual, float(np.median(keep)))

    def test_shared_additive_change(self):
        q, m = clip()
        # After the common shift the subject may be below the former background.
        delta = np.array([90, 90, 90, 90, 60, 30, 0])[:, None, None]
        moved = (q + delta).astype("u1")
        before, _ = guarded_profile(q, m, always=True)
        after, info = guarded_profile(moved, m)
        self.assertEqual(info["mode"], "relative")
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a, b)
        selected, decision = conservative_profile(moved, m)
        self.assertEqual(decision["mode"], "relative")
        np.testing.assert_array_equal(before[0], selected[0])

    def test_original_controls_remain_exact(self):
        q, m = clip()
        old = lens_profile(q, m)
        result, info = conservative_profile(q, m)
        self.assertEqual(info["mode"], "original")
        for a, b in zip(old, result, strict=True):
            np.testing.assert_array_equal(a, b)
        r = dict(focus_cost=0.2, largest_step=0.3, clip_fraction=0.4)
        self.assertFalse(dominates(r, r))
        self.assertFalse(dominates(r, dict(r, focus_cost=None)))
        self.assertFalse(dominates(r, dict(r, largest_step=0.1, focus_cost=0.23)))
        self.assertTrue(dominates(r, dict(r, largest_step=0.1)))

    def test_insufficient_support(self):
        q, m = clip()
        with self.assertRaises(ValueError):
            relative_gap(q, focus_curve(q, m), np.ones_like(m))
        with self.assertRaises(ValueError):
            relative_gap(q.astype("f"), focus_curve(q, m), m)
        with self.assertRaises(ValueError):
            guarded_profile(np.zeros_like(q), m)
