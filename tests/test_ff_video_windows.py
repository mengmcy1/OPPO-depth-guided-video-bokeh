"""Which offline video-depth windows actually contribute to the output?"""

import unittest

import numpy as np

from src.ff_video_windows import align, indices, starts


class Stub:
    @staticmethod
    def compute_scale_and_shift(x, y, mask):
        assert x.shape == y.shape == mask.shape
        return np.float32(0.8), np.float32(y.mean() / 64 - x.mean() / 80)

    @staticmethod
    def get_interpolate_frames(prev, current):
        return [p * (1.0 - i / 7) + q * (i / 7) for i, (p, q) in enumerate(zip(prev, current, strict=True))]


def full(n, planes):
    rows = []
    for offset in range(0, n, 22):
        x = planes[offset]
        if offset == 0:
            rows.extend(x)
            continue
        mask = np.ones((2 * x.shape[1], x.shape[2]), dtype=bool)
        a, b = Stub.compute_scale_and_shift(
            np.concatenate(x[:2]), np.concatenate([rows[0], rows[offset - 10]]), mask
        )
        v = np.maximum(x * a + b, 0)
        rows[-8:] = Stub.get_interpolate_frames(rows[-8:], v[2:10])
        rows.extend(v[10:])
    return np.stack(rows[:n])


class WindowTests(unittest.TestCase):
    def test_useful_final_window(self):
        for n in range(1, 224):
            expected = len(range(0, n, 22)) - (n > 22 and n % 22 in (1, 2, 3))
            self.assertEqual(len(starts(n)), expected)
            for start, seq in indices(n):
                self.assertEqual(len(seq), 32)
                if start:
                    self.assertEqual(seq[0], 0)
                    self.assertEqual(seq[1], start - 10)
                start_from = 2 if start else 0
                self.assertEqual(seq[start_from:], tuple(min(n - 1, i + start) for i in range(start_from, 32)))
        with self.assertRaises(ValueError):
            starts(0)

    def test_exact_fade_and_prefix(self):
        rng = np.random.default_rng(113)
        planes = {i: rng.standard_normal((32, 4, 5)).astype("f") for i in range(0, 224, 22)}
        # An unmodified first window is nonnegative, just like the VDA output.
        planes[0] = abs(planes[0])
        for n in range(1, 224):
            expected = full(n, planes)
            proposed = align(((s, planes[s]) for s in starts(n)), Stub, n)
            np.testing.assert_array_equal(proposed, expected)

    def test_incomplete_results_fail(self):
        blank = np.zeros((32, 2, 3), "f")
        with self.assertRaises(ValueError):
            align([(0, blank)], Stub, 26)
        with self.assertRaises(ValueError):
            align([(22, blank)], Stub, 26)
