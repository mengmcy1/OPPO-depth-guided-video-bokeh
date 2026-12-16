"""Registration and exposure identities under neighbouring observations."""

import unittest

import numpy as np
import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_alpha import distance
from src.ff_reveal import RevealHead, observe, observed_layer, temporal_observations
from src.ff_shutter import feasible


class Measurements(unittest.TestCase):
    def test_disoccluded_strip(self):
        rng = np.random.default_rng(17)
        bg = rng.integers(0, 256, size=(192, 280, 3), dtype=np.uint8)
        a = bg.copy()
        b = bg.copy()
        ma = np.zeros((192, 280), bool)
        mb = np.zeros_like(ma)
        ma[48:149, 90:164] = 1
        mb[48:149, 115:189] = 1
        a[ma] = 180
        b[mb] = 180
        obs, w, info = observe(a, distance(ma), [(b, distance(mb))])
        self.assertTrue(info)
        self.assertGreater(w[92, 94], 0.75)
        np.testing.assert_allclose(obs[92, 94], bg[92, 94], atol=2)
        self.assertEqual(w[92, 140], 0.0)
        # Neither moving along a static silhouette nor an absence of
        # background feature tracks should trigger a substitution.
        for prev, u in [(a, ma), (np.full_like(a, 150), mb)]:
            _, z, _ = observe(a, distance(ma), [(prev, distance(u))])
            self.assertEqual(z.max(), 0.0)

    def test_layer_recomposes_and_falls_back(self):
        torch.manual_seed(365)
        raw = torch.rand(1, 3, 25, 57)
        a = torch.rand_like(raw[:, :1])
        b, pm = feasible(srgb_to_linear(raw), torch.rand_like(raw), a)
        d = 15 * (a - 0.5)
        obs = torch.rand_like(raw)
        net = RevealHead().eval()
        with torch.no_grad():
            net.output.weight.normal_(0, 0.7)
            for mode in ["copy", "observed", "match", net]:
                for w in [torch.zeros_like(a), torch.rand_like(a)]:
                    raster = observed_layer(raw, d, (a, b, pm), obs, w, mode)
                    alpha, back, fg = raster
                    if w.max() == 0:
                        for x, y in zip(raster, (a, b, pm), strict=True):
                            self.assertTrue(torch.equal(x, y))
                    self.assertTrue((alpha >= 0).all() and (alpha <= 1).all())
                    self.assertTrue((fg >= -2e-7).all() and (fg <= alpha + 2e-7).all())
                    torch.testing.assert_close(fg + (1 - alpha) * back, srgb_to_linear(raw), rtol=0, atol=2e-7)

    def test_two_distinct_reveals(self):
        a = torch.ones(1, 3, 6, 8)
        w = a[:, :1]
        missing = 0 * w
        q = temporal_observations([(a, w), (a, missing), (a, missing)])
        self.assertTrue(torch.equal(q["paired"][1], missing))
        self.assertTrue(torch.equal(q["wide"][1], w))
        q = temporal_observations([(a, w), (a, 0.7 * w), (1 - a, w)])
        self.assertTrue(torch.equal(q["paired"][1], 0.7 * w))
        self.assertTrue(torch.equal(q["paired"][0], a))
        q = temporal_observations([(1 - a, w), (a, w)])
        self.assertLess(float(q["paired"][1].max()), 0.001)
