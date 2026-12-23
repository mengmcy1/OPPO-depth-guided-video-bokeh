import unittest

import numpy as np
import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_order_context import OrderContext, guidance, reduce_color, reduce_guide
from src.ff_signed_layers import OrderedGaussians
from src.ff_signed_observations import FEATURES


class ContextTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(15)

    def test_same_frame_reference(self):
        rgb = np.full((2, 720, 1280, 3), 91, dtype="uint8")
        q = np.zeros(rgb.shape[:3], "uint8")
        m = np.zeros_like(q, bool)
        m[:, 100:200, 120:240] = True
        q[m] = 127
        result = reduce_color(rgb)
        self.assertEqual(result.shape, (2, 4, 144, 256))
        self.assertEqual(result[:, 3].max(), 0)
        g, reference = reduce_guide(q, m)
        self.assertEqual(g.shape, result.shape)
        np.testing.assert_allclose(reference, 127 / 255.0, atol=1.0e-5)
        self.assertTrue((g[:, 1] <= g[:, 0]).all() and (g[:, 2] >= g[:, 0]).all())

    def test_single_frame_independence(self):
        cues = OrderContext(False).eval()
        data = torch.randint(256, (1, 5, 8, 48, 72), dtype=torch.uint8)
        z = torch.rand(1, 5)
        with torch.no_grad():
            y = cues(data, z)
            data[:, 1:] = 0
            z[:, 1:] = 0.5
            observed = cues(data, z)
        torch.testing.assert_close(y[:, :1], observed[:, :1])

    def test_context_changes_order_only(self):
        cue = torch.randn(1, 4, 12, 16)
        cue[:, 0] = 6.0
        cue[:, 2:] = 0.5
        hint = guidance(cue, (48, 64), depth=False)
        self.assertIsNone(hint[-1])
        model = OrderedGaussians()
        x = torch.randint(256, (1, FEATURES, 48, 64), dtype=torch.uint8)
        t = model(x)
        u = model(x, order_hint=hint)
        for item in (t, u):
            torch.testing.assert_close(
                item.central(), srgb_to_linear(x[:, :3].float() / 255), atol=3.0e-6, rtol=0
            )
            self.assertTrue((item.disparity[:-1] >= item.disparity[1:]).all())
        torch.testing.assert_close(u.alpha[1], t.alpha[1])
        torch.testing.assert_close(
            1 - (1 - u.alpha[0]) * (1 - u.alpha[2]), 1 - (1 - t.alpha[0]) * (1 - t.alpha[2])
        )
        self.assertGreater(float((t.alpha[0] - u.alpha[0]).abs().max().detach()), 0.01)
        torch.testing.assert_close(t.gauss, u.gauss)
        self.assertTrue(guidance(cue, (48, 64))[-1].shape == (1, 2, 48, 64))


if __name__ == "__main__":
    unittest.main()
