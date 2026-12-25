import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from route3_ff_query.real_aperture import MIDDLE, WALK, photographs, tally


class RealAperture(unittest.TestCase):
    def test_the_walk_is_a_video(self):
        self.assertEqual((len(WALK), len(set(WALK)), WALK[MIDDLE]), (25, 25, (8, 8)))
        self.assertTrue(all(max(abs(a - c), abs(b - d)) == 1 for (a, b), (c, d) in zip(WALK, WALK[1:])))
        self.assertTrue(all(0 <= v < 17 for p in WALK for v in p))

    def test_camera_positions_come_from_the_file_names(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("out_08_03_-1734.386719_-1242.998535_.png", "out_00_16_12.5_7.png"):
                (Path(root) / name).touch()
            found = photographs(Path(root))
        self.assertEqual(sorted(found), [(0, 16), (8, 3)])
        np.testing.assert_allclose(found[8, 3][1], [-1734.386719, -1242.998535])

    def test_scores_are_kept_apart_by_zone(self):
        distance = torch.tensor([[-30.0, -5.0, 5.0, 30.0]])
        picture, truth = torch.zeros(3, 1, 4), torch.zeros(3, 1, 4)
        picture[:, 0, 3] = 1
        self.assertEqual(tally(picture, truth, distance), dict(full=[4.0, 1.0], edge=[2.0, 0.0], inside=[2.0, 1.0]))

    def test_every_case_names_a_wide_crop_and_a_click_inside(self):
        for name, case in json.loads(Path("configs/route3-real-aperture.json").read_text())["cases"].items():
            x, y, w = case["box"]
            for a, b in case["clicks"]:
                self.assertTrue(x <= a < x + w and y <= b < y + w * 9 / 16, name)


if __name__ == "__main__":
    unittest.main()
