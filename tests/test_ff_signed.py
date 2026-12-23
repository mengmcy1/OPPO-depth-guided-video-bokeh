import os
import unittest

import numpy as np
import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_signed_layers import OrderedGaussians, distribute, optical
from src.ff_signed_observations import FEATURES


class SignedLayerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14)
        torch.set_num_threads(2)

    def test_tied_fractions(self):
        a = torch.rand(1, 1, 6, 8)
        a[..., 0] = 1.0
        p = torch.rand_like(a)
        p[..., 0] = 1.0
        parts = distribute(a, p, torch.zeros_like(p))
        torch.testing.assert_close(1.0 - (1.0 - parts[0]) * (1.0 - parts[2]), a)
        for z in (0.0, 1.0):
            front, _, rear, _ = distribute(a, torch.full_like(p, z), torch.zeros_like(p))
            torch.testing.assert_close(front, a * z)
            torch.testing.assert_close(rear, a * (1.0 - z))

    def test_sensor_reconstruction(self):
        x = torch.randint(256, (2, FEATURES, 42, 56), dtype=torch.uint8)
        net = OrderedGaussians()
        out = net(x)
        self.assertTrue((out.alpha >= 0).all() and (out.alpha <= 1).all())
        self.assertTrue((out.disparity[:-1] >= out.disparity[1:]).all())
        torch.testing.assert_close(out.weights().sum(0), torch.ones_like(out.alpha[0]), atol=3e-6, rtol=0)
        torch.testing.assert_close(out.central(), srgb_to_linear(x[:, :3].float() / 255.0), atol=3e-6, rtol=0)
        unit = torch.zeros(1, 2)
        image, w = optical(out, unit, 0.4, method="pull")
        np.testing.assert_array_equal((image * 255).round().detach().numpy(), x[:, :3].numpy())
        query_off = net(x, use_query=False)
        y = x.clone()
        y[:, 23:] = 0
        torch.testing.assert_close(query_off.central(), net(y).central())
        torch.testing.assert_close(query_off.colors, net(y).colors)
        (
            out.weights().square().mean() + out.colors.mean() + out.disparity.mean() + out.gauss.mean()
        ).backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in net.parameters()))

    @unittest.skipUnless(os.getenv("OPPO_TEST_GS_CUDA") == "1", "explicit GPU required")
    def test_splat_grad(self):
        x = torch.randint(256, (1, FEATURES, 64, 64), dtype=torch.uint8, device="cuda")
        net = OrderedGaussians().cuda()
        out = net(x)
        closed, _ = optical(out, torch.zeros(1, 2, device="cuda"), 0.7)
        torch.testing.assert_close((closed * 255).round().byte(), x[:, :3])
        im, w = optical(out, torch.tensor([[1.0, 3.0], [-2.0, 1.0]], device="cuda"), 0.7)
        (im.square().mean() + w.mean() * 0.01).backward()
        self.assertTrue(torch.isfinite(net.last.weight.grad).all())
        self.assertGreater(float(net.last.weight.grad[-24:].abs().max()), 1.0e-9)


if __name__ == "__main__":
    unittest.main()
