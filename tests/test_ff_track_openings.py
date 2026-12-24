import unittest

import cv2
import numpy as np

from src.ff_track_openings import carve, clearest, openings, see_through


def wheel(x=100, hole=True, shape=(160, 240)):
    m = np.zeros(shape, "u1")
    cv2.circle(m, (x, 80), 50, 1, -1)
    if hole:
        cv2.circle(m, (x, 80), 35, 0, -1)
        cv2.circle(m, (x, 80), 12, 1, -1)
    return m > 0


def depth(solid):
    return np.where(solid, 0.8, 0.1).astype("f4")


class Openings(unittest.TestCase):
    def test_wheel_is_opened_without_moving_the_outline(self):
        old = np.stack([wheel(hole=False), wheel(), wheel(hole=False)])
        new = np.stack([wheel()] * 3)
        q = np.stack([depth(wheel())] * 3)
        self.assertEqual(clearest(old, q), 1)
        result = carve(old, new, q)
        np.testing.assert_array_equal(result[1], old[1])
        self.assertGreater((old[0] & ~result[0]).sum(), 0.9 * openings(wheel()).sum())
        self.assertFalse((result & ~old).any())
        np.testing.assert_array_equal(result[0] | openings(result[0]), old[0])

    def test_part_at_the_subject_depth_stays(self):
        solid = wheel(hole=False)
        q = depth(solid)[None]
        self.assertIsNone(clearest(wheel()[None], q))
        np.testing.assert_array_equal(carve(solid[None], wheel()[None], q)[0], solid)

    def test_wheel_cut_by_the_frame_opens_despite_a_slit_at_the_border(self):
        solid, hollow = wheel(10, hole=False), wheel(10)
        old = solid.copy()
        old[78:82, 0:6] = False
        result = carve(old[None], hollow[None], depth(hollow)[None])[0]
        gap = solid & ~hollow
        self.assertGreater((gap & ~result).sum(), 0.9 * gap.sum())
        self.assertFalse((result & ~old).any())

    def test_lost_limb_is_not_an_opening(self):
        old = wheel(hole=False)
        new = old.copy()
        new[:, 120:] = False
        np.testing.assert_array_equal(carve(old[None], new[None], depth(old)[None])[0], old)

    def test_no_scenery_or_contrast_keeps_the_mask(self):
        full = np.ones((80, 80), bool)
        gap = np.zeros_like(full)
        gap[30:50, 30:50] = True
        self.assertFalse(see_through(np.full(full.shape, 0.5, "f4"), gap, full).any())
        self.assertFalse(see_through(np.full((160, 240), 0.5, "f4"), openings(wheel()), wheel()).any())


if __name__ == "__main__":
    unittest.main()
