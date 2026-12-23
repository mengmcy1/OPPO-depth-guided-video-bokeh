import unittest
from dataclasses import replace

import numpy as np
import torch

from src.ff_gs_scene import LocalGS
from src.ff_local_occlusion import compose_layers, ownership
from src.ff_optical_gs import Layers


class SpatialSwitch(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(123)
        shape = (1, 1, 80, 128)
        pilot = torch.zeros(*shape)
        active = pilot.clone()
        active[..., 45:57, 10:19] = 1
        self.rgb = torch.rand(1, 3, *shape[-2:])
        self.motion = self.scene(active, True)
        self.general = self.scene(torch.rand_like(pilot), False)

    def scene(self, n, active):
        a = torch.rand_like(n)
        rgb = self.rgb
        d = torch.cat([torch.ones_like(a), torch.zeros_like(a)], 1)
        axes = rgb.new_zeros(1, 12, *rgb.shape[-2:])
        opacity = torch.cat([rgb * n, n], 1)[0]
        return Layers(
            rgb * a,
            rgb,
            a,
            d,
            axes,
            torch.zeros_like(d),
            blocker=(opacity, 1.2 + n[0, 0]),
            blocker_axes=(axes[0, :6] if active else None),
        )

    def test_complete_columns(self):
        a = LocalGS.encode(self.general, filtered=True)
        b = LocalGS.encode(self.motion, filtered=True)
        at = ownership(self.motion)
        combined = compose_layers(a, b, at)
        self.assertEqual(int(at.sum()), 18 * 15)
        for layer in ("front", "rear", "blocker"):
            part = getattr(combined, layer)
            for valid, view in [(at, b), (~at, a)]:
                src = getattr(view, layer)
                for attr in ("density", "mean", "covariance", "texture", "disparity"):
                    x = getattr(part, attr)
                    y = getattr(src, attr)
                    if attr in ("texture", "disparity"):
                        x, y = x[..., valid], y[..., valid]
                    else:
                        x, y = x[valid.flatten()], y[valid.flatten()]
                    torch.testing.assert_close(x, y, atol=0, rtol=0)
        front = combined.front.texture
        near = combined.blocker.texture
        value = near[:3] + (1 - near[3:]) * (front[:3] + (1 - front[3:]) * combined.rear.texture)
        torch.testing.assert_close(value, self.rgb[0])

    def test_protect_target(self):
        q = np.zeros((80, 128), bool)
        q[20, 90] = True
        support = ownership(self.motion, q).numpy()
        self.assertTrue(support[50, 10])
        self.assertTrue(support[52, 122])
        self.assertFalse(support[53, 123])
        with self.assertRaises(ValueError):
            ownership(self.general)
        with self.assertRaises(ValueError):
            ownership(self.motion, q.T)

    def test_mismatch(self):
        a = LocalGS.encode(self.general)
        b = LocalGS.encode(self.motion)
        mask = ownership(self.motion)
        with self.assertRaises(ValueError):
            compose_layers(a, b, mask.float())
        with self.assertRaises(ValueError):
            compose_layers(a, replace(b, filtered=True), mask)


if __name__ == "__main__":
    unittest.main()
