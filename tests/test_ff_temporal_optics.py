"""Numerical controls for the optical stability ablations."""

import unittest

import numpy as np
import torch

from src.ff_defocus import DefocusHead, guarded, projected
from src.ff_shutter import background_radius, layer_mix
from src.ff_temporal_optics import mix, recombine, trajectory


class TimeFilter(unittest.TestCase):
    def setUp(self):
        self.flow = np.zeros((8, 10, 2), dtype="f")
        self.pair = self.flow, self.flow

    @staticmethod
    def field(d=3, g=50, mask=0):
        return torch.tensor([g, mask, d], dtype=torch.float32)[None, :, None, None].expand(1, 3, 16, 20)

    def test_constant_velocity(self):
        p = trajectory(self.field(4), self.field(2), self.field(6), self.pair, self.pair)
        self.assertEqual(p.delta.abs().max(), 0)
        p = trajectory(self.field(-4), self.field(-3), self.field(-3), self.pair, self.pair)
        torch.testing.assert_close(p.delta, torch.full_like(p.delta, 0.4))

    def test_missed_matches(self):
        for a in (self.field(-5), self.field(mask=1)):
            p = trajectory(self.field(), a, self.field(6), self.pair, self.pair)
            self.assertEqual(p.weight.max(), 0)
        p = trajectory(self.field(mask=1), self.field(7, mask=1), self.field(4, mask=1), self.pair, self.pair)
        self.assertEqual(p.delta.abs().max(), 0)
        p = trajectory(
            self.field(), self.field(4), self.field(4), (self.flow + 1.5, self.flow - 1.5), self.pair
        )
        self.assertEqual(p.delta[0, 0, -1].abs().max(), 0)
        self.assertEqual(p.delta[0, 0, :, -1].abs().max(), 0)
        self.assertGreater(p.delta[0, 0, 0, 0], 0.39)

    def test_transport_probability_sum_and_current_image(self):
        torch.manual_seed(123)
        frame = self.field()
        p = trajectory(frame, frame, frame, self.pair, self.pair)
        q, m, r = (torch.randn(1, 12, 16, 20).softmax(1) for _ in range(3))
        blend = mix(q, m, r, p)
        torch.testing.assert_close(blend, 0.5 * q + 0.25 * (m + r))
        torch.testing.assert_close(blend.sum(1), torch.ones_like(blend[:, 0]))
        self.assertTrue((blend >= 0).all())
        head = DefocusHead("weights")
        x = torch.rand(1, 17, 16, 20)
        x[:, 12:13] = (x[:, 12:13] - 0.5) * 10
        x[:, 13:14] *= -4
        image, base, d = x[:, :3], x[:, 3:6], x[:, 12:13]
        z = x[:, 13:14]
        base_weights = head.coefficients(x).softmax(1)
        expected = head(x)
        torch.testing.assert_close(head(x, probabilities=base_weights), expected, rtol=0, atol=0)
        projected_color = projected(image, base, d)

        def protect(out):
            return guarded(x, out, control=projected_color, variant="low")

        trust = layer_mix(z, d, background_radius(z, d))
        c = torch.rand_like(base)

        def lens(low):
            return torch.lerp(low, c, trust)

        old = protect(expected)
        state = ({"adaptive": lens(old), "low": old, "projected": projected_color}, x, base_weights)
        torch.testing.assert_close(recombine(head, state, base_weights), lens(old), rtol=0, atol=0)
        torch.testing.assert_close(recombine(head, state, blend), lens(protect(head(x, probabilities=blend))))
