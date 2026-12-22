"""Summary units and exclusion of synthetic occluder labels from input."""

import unittest

import numpy as np
from route3_ff_query.overall_rod_audit import location
from route3_ff_query.overall_synthetic import SPATIAL, combine, numbers, pair_stats


def item(mse, weight):
    n = 1024 * 576 * 25
    data = {
        "mean": dict(PSNR=-10 * np.log10(mse), SSIM=0.9, LPIPS=0.1, FD=0.3, RM=0.002),
        "sse": {k: [n, n * mse] for k in SPATIAL if k != "visible"},
        "frame_mse": [mse] * 25,
        "pair_fd": [0.3] * 24,
        "pair_rm": [0.002] * 24,
    }
    return numbers(data, [[weight, weight * mse, weight, weight * 0.002]] * 25)


class SummaryTests(unittest.TestCase):
    def test_weights_versus_clip_mean(self):
        examples = [{"scores": {"step": item(v, w)}} for v, w in ((0.01, 1.0), (0.0001, 9.0))]
        scores = combine(examples, "step")
        self.assertAlmostEqual(scores["PSNR"], 30.0)
        self.assertAlmostEqual(scores["full"], -10 * np.log10(0.0101 / 2))
        self.assertAlmostEqual(scores["visible"], -10 * np.log10(0.0109 / 10))
        self.assertAlmostEqual(scores["visible_RM"], 0.002)

    def test_unchanged_clips_contribute_and_mismatched_masks_are_rejected(self):
        before = [item(0.002, i) for i in (1.0, 2.0, 3.0)]
        after = [item(0.001, 1.0), *before[1:]]
        delta = pair_stats(after, before)
        self.assertEqual(delta["PSNR"]["tie"], 2)
        self.assertEqual(delta["PSNR"]["greater"], 1)
        self.assertAlmostEqual(delta["visible"]["pooled"], 10 * np.log10(0.012 / 0.011))
        with self.assertRaises(ValueError):
            pair_stats([item(0.001, 3.0), *before[1:]], before)

    def test_evaluation_cores_follow_the_synthetic_motion(self):
        p = dict(extra_x=500.0, extra_velocity=(1.0, 0.0), extra_width=12.0, extra_slope=0.0)
        center = location(p, 12, 0)
        second = location(p, 12, 1)
        after = location(p, 22, 0)
        self.assertFalse(np.any(center & second))
        np.testing.assert_array_equal(after[:, 8:], center[:, :-8])


if __name__ == "__main__":
    unittest.main()
