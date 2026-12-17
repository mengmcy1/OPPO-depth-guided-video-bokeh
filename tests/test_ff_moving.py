"""Nonoverlap, ambiguity and unchanged inputs for optional translation."""

import unittest

import numpy as np

from src.ff_near_track import LayerTracks


class Movement(unittest.TestCase):
    @staticmethod
    def run_cases(locations, *, compensate):
        tube = LayerTracks(compensate=compensate)
        poses = []
        for group in locations:
            m = np.zeros((160, 320), bool)
            m[40:120, 60:260] = True
            a = np.zeros_like(m, "f")
            for x in group:
                a[:, x : x + 4] = 1
                m[:, x : x + 4] = False
            tube.observe(m, a, 3 * a, 4 * a)
            poses.append(a.copy())
        summary = tube.summary()
        result = [tube.region(j, a) for j, a in enumerate(poses)]
        return tube, summary, result, poses

    def test_known_translation_with_and_without_overlap(self):
        data = [[126 + j * 5] for j in range(5)]
        _, initial, _, _ = self.run_cases(data, compensate=False)
        assert initial["used"] == 0
        tube, report, regions, poses = self.run_cases(data, compensate=True)
        self.assertEqual(report["used"], 1)
        self.assertEqual(report["frames"], 5)
        self.assertEqual([x[2:] for x in tube.translated], [(0, 5)] * 4)
        for gate, alpha in zip(regions, poses, strict=True):
            self.assertTrue((gate[alpha > 0.5] > 0.5).all())
        with self.assertRaises(ValueError):
            tube.observe(poses[0] > 0.5, poses[0], poses[0], poses[0])

    def test_matching_never_steals_a_direct_link(self):
        data = [[100, 112], [100, 118], [100, 124]]
        tube, result, _, _ = self.run_cases(data, compensate=True)
        self.assertEqual(result["tracks"], 2)
        self.assertEqual(result["used"], 2)
        self.assertEqual(len(tube.translated), 2)

    def test_out_of_range_and_reciprocal_ambiguity(self):
        for group in ([[95], [112], [129]], [[110], [104, 116], [110]], [[104, 116], [110], [104, 116]]):
            tube, result, _, _ = self.run_cases(group, compensate=True)
            self.assertEqual(result["used"], 0)
            self.assertEqual(tube.translated, [])
