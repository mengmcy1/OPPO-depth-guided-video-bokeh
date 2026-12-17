"""Ground-truth support in the two hand-checked presentation clips."""

import unittest

import numpy as np

from scripts.route3_ff_optics.flow_cases import support
from scripts.route3_ff_optics.flow_radius import scores, static_interior


class PairRegion(unittest.TestCase):
    def test_swept_silhouette_and_undisturbed_background(self):
        alpha = np.zeros((11, 48, 72), "f")
        for j in range(len(alpha)):
            alpha[j, 10:36, 8 + j * 2 : 30 + j * 2] = 1.0
        shots = np.zeros((11, 4, 48, 72, 3), "uint8")
        shots[1, 0, 1, 1] = 3
        shots[1, 1, 2, 1] = 2
        shots[1, 3, 3, 2] = 10
        fg, bg = support(alpha, shots, [2.0, 0.0])
        self.assertEqual(bg.shape, (10, 48, 72))
        self.assertTrue(fg[0, 21, 22])
        self.assertFalse(fg[0, 21, 9])
        self.assertFalse(fg[0, 21, 31])
        self.assertEqual(bg[0, 21, 8], 0)
        self.assertEqual(bg[0, 21, 31], 0)
        self.assertEqual(bg[0, 1, 1], 0)
        self.assertEqual(bg[0, 2, 1], 0)
        # Method errors must not remove a pixel from the evaluation.
        self.assertGreater(bg[0, 3, 2], 0)
        self.assertTrue((bg[0, :, 45:] > 8).all())
        self.assertFalse((fg & (bg > 0)).any())

    def test_radius_support_does_not_select_using_method_predictions(self):
        alpha = np.zeros((4, 64, 70), "f")
        alpha[2, 30:33, 29:34] = 1
        x = np.zeros((4, 4, 64, 70, 3), "uint8")
        x[1, 0, 10, 10] = 1
        x[2, 1, 11, 10] = 1
        x[3, 2:, 12, 10] = 1
        ok = static_interior(alpha, x, guard=5)
        self.assertFalse(ok[10, 10] or ok[11, 10] or ok[30, 35] or ok[4, 11])
        self.assertTrue(ok[12, 10])

    def test_time_average_yields_same_radius_ranking_for_both_costs(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(6, 4, 60, 92, 3))
        mask = rng.random(x.shape[2:4]) > 0.2
        mask[:5] = mask[-5:] = False
        mask[:, :5] = mask[:, -5:] = False
        a, b = rng.normal(size=(2, *x.shape[2:]))
        expected = np.mean([scores(a, y, mask) - scores(b, y, mask) for y in x], axis=0)
        result = scores(a, x.mean(0), mask) - scores(b, x.mean(0), mask)
        np.testing.assert_allclose(result, expected, atol=1.0e-10)


if __name__ == "__main__":
    unittest.main()
