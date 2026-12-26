"""Motion of two layers from flow that is known, without a flow network."""

import unittest

import numpy as np
import torch

from src.ff_background_store import pixels
from src.ff_layer_motion import at_rest, continued, plane_motion, residual

H, W = 120, 160


def flow_of(plane, uv):
    p = torch.cat([uv, torch.ones_like(uv[..., :1])], -1) @ torch.as_tensor(plane, dtype=torch.float64).T
    return p[..., :2] / p[..., 2:] - uv


class LayerMotion(unittest.TestCase):
    plane = np.array([[1.01, 0.02, 4.0], [-0.015, 0.99, -3.0], [2e-5, -3e-5, 1.0]])

    def test_plane_is_found_despite_moving_things(self):
        uv = pixels(H, W, "cpu")
        flow = flow_of(self.plane, uv)
        flow[30:70, 40:90] += torch.tensor([9.0, 2.0], dtype=torch.float64)
        found = plane_motion(uv, flow, torch.ones(H, W, dtype=torch.float64))
        still = torch.ones(H, W, dtype=torch.bool)
        still[30:70, 40:90] = False
        self.assertLess(float((flow_of(found, uv) - flow).norm(dim=-1)[still].max()), 0.15)

    def test_plane_needs_enough_support(self):
        uv, weight = pixels(H, W, "cpu"), torch.zeros(H, W, dtype=torch.float64)
        weight[:12, :12] = 1
        self.assertIsNone(plane_motion(uv, flow_of(self.plane, uv), weight))

    def test_residual_is_what_the_plane_does_not_explain(self):
        uv = pixels(H, W, "cpu")
        shifted = np.array([[1, 0, 5.0], [0, 1, -2.0], [0, 0, 1]])
        flow = flow_of(shifted, uv)
        self.assertLess(float(residual(uv, flow, shifted).abs().max()), 1e-4)
        flow[40:60, 40:60, 0] += 3
        self.assertTrue(torch.allclose(residual(uv, flow, shifted)[0, :, 50, 50], torch.tensor([3.0, 0.0]), atol=1e-4))

    def test_field_is_continued_from_the_nearest_measured_place(self):
        weight = torch.zeros(1, 1, H, W)
        weight[..., :60] = 1
        field = torch.full((1, 2, H, W), 50.0)
        field[:, 0, :, :60], field[:, 1, :, :60] = 2.0, -1.0
        out, trust = continued(field, weight)
        self.assertTrue(torch.allclose(out[0, :, 60, 75], torch.tensor([2.0, -1.0]), atol=1e-3))
        self.assertTrue(float(trust[0, 0, 60, 30]) == 1 and 0.2 < float(trust[0, 0, 60, 75]) < 1)
        self.assertEqual(float(trust[0, 0, 60, 150]), 0.0)


class AtRest(unittest.TestCase):
    good, poor = dict(doubt=0.05, held_out=[1.0, 0.6]), dict(doubt=0.05, held_out=[1.0, 1.0])

    def test_firm_and_better_clips_pass(self):
        self.assertTrue(at_rest([self.good, self.good, dict(doubt=None)]))

    def test_doubt_or_no_gain_fails(self):
        self.assertFalse(at_rest([self.poor] * 3))
        self.assertFalse(at_rest([dict(self.good, doubt=None)] * 3))
        self.assertFalse(at_rest([self.good, dict(doubt=0.05), dict(doubt=0.05)]))


if __name__ == "__main__":
    unittest.main()
