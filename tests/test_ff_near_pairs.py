"""No training labels in the inferred layers. Verify the paired exposure generator."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.aperture_renderer import linear_to_srgb, srgb_to_linear


class MatchedOrders(unittest.TestCase):
    def namespaces(self):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
            from route3_ff_motion.near_pairs import rear_example
            from route3_ff_motion.near_train import synth

            return rear_example, synth

    def test_joint_exposure_and_background_motion(self):
        rear, _ = self.namespaces()
        shape = (2, 1, 4, 5)
        alpha = torch.rand(shape, generator=torch.Generator().manual_seed(391))
        alpha[:, :, :, 0] = 1.0
        alpha[:, :, :, 1] = 0.0
        fg = torch.tensor([0.1, 0.2, 0.4]).view(1, 3, 1, 1)
        bg = torch.tensor([0.3, 0.15, 0.2]).view(1, 3, 1, 1)
        color = torch.tensor([0.8, 0.2, 0.3]).view(1, 3, 1, 1)
        radius = torch.zeros_like(alpha)
        radius[0] = 8.0
        raw = linear_to_srgb(alpha * fg + (1 - alpha) * bg)
        opacity = torch.full_like(alpha, 0.72)
        opacity[:, :, :, 3:] = 0.0
        expected = linear_to_srgb(alpha * fg + (1 - alpha) * (opacity * color + (1 - opacity) * bg))
        plate = torch.cat([linear_to_srgb(bg.expand_as(raw)), alpha, radius], 1)
        d = torch.full_like(alpha, -8)
        image, field = rear(raw, plate, opacity, opacity * color, d, opacity, torch.Generator().manual_seed(89))
        torch.testing.assert_close(image[0], expected[0], rtol=0, atol=0.501 / 255)
        torch.testing.assert_close(image[1], raw[1], rtol=0, atol=0)
        torch.testing.assert_close(field[1], d[1], rtol=0, atol=0)
        torch.testing.assert_close(image[:, :, :, 0], raw[:, :, :, 0], rtol=0, atol=0)
        self.assertTrue(((field >= d) & (field <= 0)).all())

    def test_sampling_sequence_and_no_untracked_changes(self):
        _, synth = self.namespaces()
        generator = torch.Generator().manual_seed(1277)
        src = torch.rand((10, 13, 144, 144), generator=generator)
        src[:, 6] = src[:, 6] > 0.5
        src[:, 7] = src[:, 7] * 5 - 6
        src[:, 12] = 9
        a, b, c, r = [torch.Generator().manual_seed(199 + j) for j in (0, 0, 0, 2)]
        delta = 0.0
        for _ in range(3):
            expected = synth(src[:, :8], a, 4, weak=True)
            q, empty = synth(src, b, 4, weak=True, negative="empty")
            x, rear = synth(src, c, 4, weak=True, negative="rear", negative_rng=r)
            for base, left, right in zip(expected, q, x, strict=True):
                self.assertTrue(torch.equal(base, left) and torch.equal(left, right))
            self.assertTrue(torch.equal(empty[1], rear[1]))
            self.assertFalse((empty[0].ne(rear[0]) & (x[3] == 0)).any())
            delta += float(abs(srgb_to_linear(rear[0]) - srgb_to_linear(empty[0])).mean())
        self.assertGreater(delta, 0)
        self.assertTrue(torch.equal(a.get_state(), b.get_state()))
        self.assertTrue(torch.equal(a.get_state(), c.get_state()))

    def test_coverage_rank_handles_structural_zero_and_tied_half(self):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
            from route3_ff_motion.near_pair_score import diagnostic, histogram
        prob = torch.tensor([0.0, 0.1, 0.5, 0.5001, 0.75, 1.0]).numpy()
        tie = histogram(0 * prob + 0.5)
        trial = diagnostic(histogram(prob), tie)
        self.assertEqual(trial["recall_at_half"], 0.5)
        self.assertEqual(trial["false_positive_at_half"], 0.0)
        missing = diagnostic(histogram(0 * prob), tie)
        self.assertIsNone(missing["fpr_at_80"])
        perfect = diagnostic(histogram(0 * prob + 1), tie)
        self.assertEqual(perfect["ap"], 1.0)
        self.assertEqual(perfect["fpr_at_80"], 0.0)

    def test_thin_intervention_requires_positive_evidence_and_no_solid_core(self):
        import numpy as np

        from src.ff_rack_near import adaptation_maps

        track = np.zeros((160, 320), bool)
        track[20:140, 40:285] = True
        c = np.zeros_like(track, dtype="f")
        c[:, 95:99] = 1
        c[:, 186:202] = 1
        track[c > 0] = False
        signed = 2 * c
        zero = np.zeros_like(c)
        r = np.full_like(c, 3.0)
        result = adaptation_maps(track, c, zero, signed=signed, radius=r)
        self.assertGreater(result["witness"][88, 196], 0.9)
        self.assertGreater(result["thin"][88, 96], 0.95)
        self.assertEqual(result["thin"][88, 196], 0.0)
        for values in adaptation_maps(track, c, zero, signed=-signed, radius=r).values():
            np.testing.assert_array_equal(values, zero)

    def test_matching_requires_consecutive_support_and_unique_overlap(self):
        import numpy as np

        from src.ff_near_track import LayerTracks

        def trace(offsets, active):
            history = LayerTracks()
            masks = []
            for j, x in enumerate(offsets):
                raw = np.zeros((140, 320), "f")
                raw[:, x : x + 6] = 1
                mask = np.zeros(raw.shape, bool)
                mask[20:120, 70:260] = True
                mask[raw > 0] = False
                history.observe(mask, raw, raw * (2 if j in active else -1), raw * 5.0)
                masks.append(raw)
            result = history.summary()
            applied = [history.region(j, a).max() > 0.5 for j, a in enumerate(masks)]
            return result, applied

        y, applied = trace([140, 141, 142, 143, 144], (1, 2, 3))
        self.assertEqual(y, dict(tracks=1, used=1, frames=5))
        self.assertTrue(all(applied))
        y, applied = trace([140] * 5, (1, 2, 4))
        self.assertEqual(y["used"], 0)
        # A jump of two pixels for a six-pixel bar gives IoU exactly .5.
        y, applied = trace([140, 140, 142, 142, 142], (0, 1, 2))
        self.assertEqual(y["tracks"], 2)
        self.assertFalse(any(applied))

    def test_only_the_stationary_crossing_is_supported(self):
        import numpy as np

        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
            from route3_ff_motion.near_static import static_support

        rgb = np.zeros((6, 44, 64, 3), "uint8")
        rgb[:3, :] = 255
        rgb[:, :, 30:34] = 100
        m = np.zeros(rgb.shape[:3], "f")
        m[:3, :, :] = 1
        m[:, :, 30:34] = 0
        support = static_support(rgb, m)
        np.testing.assert_array_equal(support, m[0] == 0)
        np.testing.assert_array_equal(static_support(rgb[1:], m[1:]), False)
        rgb[-1, :, 30:34] += 3
        np.testing.assert_array_equal(static_support(rgb, m), False)

    def test_interventions_include_all_cue_orders(self):
        import numpy as np

        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
            from route3_ff_motion.near_attribution import marginal

        inputs = np.array([(0.2 if i & 2 else 0) + (0.4 if i & 5 == 5 else 0) for i in range(8)])
        vals = marginal(inputs)
        np.testing.assert_allclose([vals[k] for k in ("rgb", "track", "disparity")], 0.2, rtol=1.0e-6)
