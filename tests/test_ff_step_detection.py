"""Local depth evidence and the finite observation history."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.ff_aperture_motion import motion_weight
from src.ff_aperture_motion import patch as make_patch
from src.ff_depth_step import StepHead, StepVerifier, features, pair_labels
from src.ff_step_history import commit_to_edge, retain
from src.ff_step_layers import propose


class TestStep(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.rgb = torch.zeros(1, 3, 40, 58)
        self.rgb[:, :, :, :30] = 0.8
        self.rgb[:, :, :, 30:] = 0.2
        self.d = torch.zeros_like(self.rgb[:, :1])
        self.d[:, :, :, 30:] = -8.0
        self.empty = torch.zeros_like(self.d, dtype=torch.bool)
        self.net = StepHead()

    def test_directed_labels(self):
        a = torch.tensor([[[[1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]]])
        out = pair_labels(a)
        self.assertEqual(out[0, 0].tolist(), [[0, 1, -1], [2, 1, -1]])
        self.assertEqual(out[0, 1].tolist(), [[1, 0, 0], [-1, -1, -1]])

    def test_native_invariance(self):
        a, b = [features(self.rgb, self.d + c) for c in (0.0, 3.0)]
        torch.testing.assert_close(a.x, b.x, atol=5.0e-5, rtol=1.0e-5)
        m, p = self.net(a)
        self.assertEqual(m.shape, self.d.shape)
        self.assertEqual(p.shape, (1, 2, 3, 40, 58))
        self.assertEqual(StepVerifier()(a).shape, self.d.shape)
        self.assertFalse(m.isnan().any())

    def test_skip_and_recover(self):
        self.assertIsNone(propose(self.rgb, self.d * 0, self.empty, 12.0, self.net))
        self.assertIsNone(propose(self.rgb, self.d, ~self.empty, 12.0, self.net))
        with torch.no_grad():
            proposal = propose(self.rgb, self.d, self.empty, 12.0, self.net)
        self.assertTrue((proposal.support[:, :, :, 28:31] > 0.9).any())
        self.assertFalse(proposal.support[:, :, :, :4].any())
        for name in ("net", "hard", "color"):
            pair = proposal.surfaces(name)
            torch.testing.assert_close(
                pair.fg + (1 - pair.alpha) * pair.bg, proposal.rgb, rtol=0, atol=2.0e-7
            )
        self.assertGreaterEqual(float(proposal.footprint_support(18).sum()), float(proposal.support.sum()))

    def test_motion_needs_reciprocal_independent_view(self):
        proposal = propose(self.rgb, self.d, self.empty, 12.0, self.net)
        proposal.mattes["net"] = proposal.mattes["hard"]
        pairs = torch.zeros(3, 2, 40, 58, 2)
        self.assertEqual(float(motion_weight(proposal, self.d, pairs).max()), 0.0)
        # Vertical motion on only one side. Test one and two valid witnesses.
        pairs[0, 0, :, :30, 1] = 4
        pairs[0, 1, :, :30, 1] = -4
        self.assertEqual(float(motion_weight(proposal, self.d, pairs).max()), 0.0)
        pairs[1] = pairs[0]
        scores = motion_weight(proposal, self.d, pairs)
        self.assertGreater(float(scores[0, 0, 19, 29]), 0.99)
        pairs[:, 1] = 0
        self.assertEqual(float(motion_weight(proposal, self.d, pairs).max()), 0.0)
        disk = torch.tensor([[0.1, 0.0], [-0.1, 0.0]])
        self.assertIsNone(make_patch(proposal, self.d, scores * 0, disk, maximum=20.0))
        self.assertIsNotNone(make_patch(proposal, self.d, scores, disk, maximum=20.0))

    def test_short_confirmation_cannot_seed_itself(self):
        raw = np.zeros((9, 11, 3), dtype="uint8")
        y, x = np.mgrid[:9, :11].astype("f")
        motion = np.ones_like(x)
        row = motion.copy()
        coords = np.stack([x, y], -1)
        with patch("src.ff_step_history.previous_map", return_value=(coords, x >= 0)):
            _, mem = retain(raw, motion, row)
            row[:, 0] = 0
            for j in range(3):
                use, mem = retain(raw, 0 * motion, row, mem)
                self.assertEqual(float(use[4, 4]), float(j < 2))
                self.assertFalse(use[:, 0].any())

    def test_decision_is_shared_across_the_active_band(self):
        sites = np.zeros((36, 48), bool)
        sites[:, 11] = sites[:, 35] = True
        mask = np.zeros(sites.shape, "f")
        mask[:, :20] = 1.0
        mask[9:15, 15:18] = 0.0
        gate = commit_to_edge(mask, sites)
        self.assertEqual(float(gate[11, 16]), 1.0)
        self.assertEqual(float(gate[11, 29]), 0.0)
        self.assertFalse(commit_to_edge(mask, sites & False).any())


if __name__ == "__main__":
    unittest.main()
