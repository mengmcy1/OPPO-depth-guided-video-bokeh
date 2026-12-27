"""Rays through the aperture grow with its area."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import torch

from route3_ff_query.infer import rays
from src.ff_quadrature import pupil


class Rays(unittest.TestCase):
    def test_nominal_strength_is_as_before_and_wide_apertures_get_more(self):
        self.assertEqual([rays(None, v) for v in (0, 0.5, 1, 2, 4)], [32, 32, 32, 128, 128])
        self.assertTrue(32 < rays(None, 1.5) < 128)
        self.assertEqual(rays(48, 2), 48)

    def test_every_number_makes_a_balanced_pupil(self):
        for v in (1, 1.1, 1.3, 1.5, 1.8, 2, 3):
            disk = pupil(rays(None, v), 1.0, device="cpu", dtype=torch.float64, scheme="split")
            self.assertEqual(len(disk), rays(None, v))
            self.assertLess(float(disk.mean(0).norm()), 1e-3)
            self.assertLessEqual(float(disk.norm(dim=1).max()), 1.0 + 1e-6)


if __name__ == "__main__":
    unittest.main()
