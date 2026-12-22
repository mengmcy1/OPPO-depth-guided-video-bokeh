"""Repeated thin foregrounds. Colors are arbitrary and never select a pole."""

import unittest

import numpy as np
import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_repeated_posts import (
    Line,
    active_run,
    confirmed,
    detect,
    ordered,
    propose_posts,
    scene_for_posts,
)


class RepeatedPostsTests(unittest.TestCase):
    def setUp(self):
        self.height = np.full((288, 512), -7.0, dtype="f")
        self.rgb = np.full((288, 512, 3), 132, dtype="uint8")
        self.track = np.zeros_like(self.height, bool)
        for i, (x, width, z) in enumerate([(55, 22, 4.0), (189, 16, 1.0), (289, 15, -1.0), (377, 10, -3.0)]):
            self.height[:, x : x + width] = z
            self.rgb[:, x : x + width] = [12, 90, 210 - i * 26]

    def test_neutral_rgb_not_a_color_key(self):
        lines = detect(self.height)
        self.assertTrue(ordered(lines, self.height.shape))
        self.assertEqual(len(lines), 4)
        self.assertEqual([round(q.height) for q in lines], [4, 1, -1, -3])
        self.assertFalse(ordered(lines[:2], self.height.shape))
        self.assertEqual(detect(self.height * 0), [])

    def test_subject_can_hide_a_post(self):
        self.track[100:144, 161:215] = True
        layout = propose_posts(self.rgb, self.height, self.track, detect(self.height))
        self.assertGreater(layout.matte[70, 196], 0.9)
        self.assertLess(layout.matte[112, 196], 0.001)
        self.assertFalse(layout.matte[self.track].any())
        scene = scene_for_posts(self.rgb, layout, 12.0, "cpu")
        x = srgb_to_linear(torch.as_tensor(self.rgb).permute(2, 0, 1)[None].float() / 255)
        torch.testing.assert_close(scene.fg + (1.0 - scene.alpha) * scene.bg, x, atol=2.0e-7, rtol=0.0)

    def test_observed_rows_and_short_runs(self):
        self.assertEqual(
            active_run([False, True, True, False, True, True, True]).tolist(),
            [False, False, False, False, True, True, True],
        )
        template = detect(self.height)
        q = template[1]
        shorter = Line(140, q.center, q.slope, q.width, q.height, 2, 140, 0.1)
        middle = [template[0], shorter, *template[2:]]
        valid = confirmed([template, middle, template], self.height.shape)
        self.assertEqual(valid[1][1].bottom, template[1].bottom)
        self.assertEqual(valid[1][1].height, shorter.height)
        self.assertEqual(confirmed([template, [], template], self.height.shape), [[], [], []])


if __name__ == "__main__":
    unittest.main()
