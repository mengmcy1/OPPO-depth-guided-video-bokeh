"""A video held upright is processed upright, at the full number of pixels."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.ff_query_inference import resize, working_size
from src.ff_video_io import read_clip
from src.ff_video_subjects import placed


def folder(root, w, h):
    """Five frames with a white dot at a quarter of the width and three quarters of the height."""
    out = Path(root) / f"{w}x{h}"
    out.mkdir()
    image = np.zeros((h, w, 3), "u1")
    cv2.circle(image, (round(0.25 * (w - 1)), round(0.75 * (h - 1))), max(4, w // 40), (255, 255, 255), -1)
    for j in range(5):
        cv2.imwrite(str(out / f"{j:05}.png"), image)
    return out


class Upright(unittest.TestCase):
    def test_every_shape_keeps_its_place_and_as_many_pixels_as_fit(self):
        wanted = {(1920, 1080): (1024, 576), (1080, 1920): (576, 1024), (1440, 1080): (768, 576), (1080, 1440): (576, 768), (720, 720): (576, 576)}
        with tempfile.TemporaryDirectory() as root:
            for (w, h), size in wanted.items():
                rgb, _, shape, roi = read_clip(folder(root, w, h), None, upright=True)
                self.assertEqual(shape[:2], (h, w))
                self.assertEqual(rgb.shape[1:3], (1280, 720) if h > w else (720, 1280))
                x, y = placed((0.25, 0.75), roi)
                self.assertGreater(int(rgb[0, y, x].min()), 200)
                small = resize(rgb[0])
                left, top, wide, tall = (round(v * 0.8) for v in roi)
                self.assertEqual((wide, tall), size)
                self.assertEqual(small.shape[1::-1], working_size(rgb.shape[1:3]))
                self.assertGreater(int(small[round(y * 0.8), round(x * 0.8)].min()), 200)
                self.assertLessEqual(left + wide, small.shape[1])
                self.assertLessEqual(top + tall, small.shape[0])

    def test_wide_canvas_unless_asked(self):
        with tempfile.TemporaryDirectory() as root:
            rgb, _, _, roi = read_clip(folder(root, 1080, 1920), None)
            self.assertEqual((rgb.shape[1:3], roi), ((720, 1280), (440, 0, 400, 720)))


if __name__ == "__main__":
    unittest.main()
