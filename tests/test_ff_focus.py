"""Where a lens focuses on a subject that has depth of its own."""

import unittest

import torch

from src.ff_relief import MODEST, focus_depths

R = 6.4


def frame(tilt=0.3, h=80, w=160):
    """A subject whose right side is nearer by 2 * tilt than its left side."""
    distance = torch.full((1, 1, h, w), -10.0)
    distance[..., 10:-10, 20:-20] = 12.0
    x = torch.linspace(-1, 1, w - 40)
    signed = torch.full((1, 1, h, w), -R)
    signed[..., 10:-10, 20:-20] = tilt * R * x
    return signed, distance


class Focus(unittest.TestCase):
    def test_near_part_without_a_point(self):
        s, d = zip(*[frame()] * 5)
        found = focus_depths(s, d, R)
        self.assertEqual(len(found), 5)
        self.assertTrue(all(0.15 < v / MODEST < 0.3 for v in found))

    def test_flat_subject_needs_no_shift(self):
        s, d = zip(*[frame(0.0)] * 4)
        self.assertTrue(all(abs(v) < 1e-4 for v in focus_depths(s, d, R)))

    def test_point_keeps_its_rank_while_the_relief_grows(self):
        s, d = zip(*(frame(0.1 + 0.02 * k) for k in range(12)))
        left, right = (focus_depths(s, d, R, point=(x, 40), spread=0.5) for x in (45, 115))
        self.assertTrue(all(a < 0 < b for a, b in zip(left, right)))
        self.assertGreater(right[-1], 2 * right[0])

    def test_clip_is_smooth_and_survives_a_lost_subject(self):
        frames = [frame(0.3 if k % 2 else 0.1) for k in range(12)]
        frames[5] = (frames[5][0], torch.full_like(frames[5][1], -5.0))
        found = torch.tensor(focus_depths(*zip(*frames), R))
        self.assertTrue(bool(torch.isfinite(found).all()))
        self.assertLess(float(found.diff().abs().max()), 0.03)


if __name__ == "__main__":
    unittest.main()
