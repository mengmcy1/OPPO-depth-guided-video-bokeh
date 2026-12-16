import unittest

import cv2
import numpy as np
import torch

from src.ff_alpha import CoverageNet, covered_layer, features, predict, supplement
from src.ff_matte import apply_silhouette


class CoverageTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((67, 81), bool)
        self.mask[:, :40] = True
        self.alpha = cv2.GaussianBlur(self.mask.astype("f"), (0, 0), 2.0)
        self.front = np.array([0.85, 0.6, 0.2], dtype="f")
        self.rear = np.array([0.12, 0.22, 0.54], dtype="f")
        self.rgb = self.alpha[..., None] * self.front + (1 - self.alpha[..., None]) * self.rear
        self.radius = np.where(self.mask, 0, -4).astype("f")

    def test_prediction_shape_support_and_grad(self):
        rgb = (255 * self.rgb).astype("uint8")
        net = CoverageNet().eval()
        x, d = features(rgb, self.mask)
        y = net(torch.tensor(x.transpose(2, 0, 1))[None])
        self.assertEqual(tuple(y.shape), (1, 1, *self.mask.shape))
        y.mean().backward()
        self.assertTrue(torch.isfinite(net.end.weight.grad).all())
        a = predict(net, rgb, self.mask)
        self.assertTrue(((a >= 0) & (a <= 1)).all())
        np.testing.assert_array_equal(a[abs(d) > 12], self.mask[abs(d) > 12])
        for filled in (False, True):
            m = np.full(self.mask.shape, filled)
            np.testing.assert_array_equal(predict(net, rgb, m), m)

    def test_closed_aperture_and_feasible_premultiplication(self):
        m = covered_layer(self.rgb, self.mask, self.alpha, None, self.radius)
        self.assertGreater(m.confidence.max(), 0.9)
        self.assertTrue(np.all(m.foreground >= 0))
        self.assertTrue(np.all(m.foreground <= self.alpha[..., None] + 1.0e-6))
        self.assertTrue(np.all(m.foreground <= self.rgb + 1.0e-6))
        self.assertTrue(np.all(m.foreground + m.transmittance >= self.rgb - 1.0e-6))
        x = torch.tensor(self.rgb)[None]
        output = apply_silhouette(x, torch.ones_like(x), torch.zeros((1, 1, 1, 1)), m)
        self.assertTrue(torch.equal(output, x))
        with self.assertRaises(ValueError):
            covered_layer(self.rgb, self.mask, self.alpha + 1, None, self.radius)

    def test_no_far_support_reverts_to_original(self):
        m = covered_layer(self.rgb, self.mask, self.alpha, None, -self.radius)
        self.assertFalse(m.confidence.any())
        original = covered_layer(self.rgb, self.mask, self.alpha, None, self.radius)
        test = supplement(self.rgb, self.mask, self.alpha, original, 5 * self.radius)
        x = torch.tensor(self.rgb)[None]

        def comp(matte):
            return apply_silhouette(x, torch.ones_like(x), torch.ones((1, 1, 1, 1)), matte)

        torch.testing.assert_close(comp(test), comp(original))


if __name__ == "__main__":
    unittest.main()
