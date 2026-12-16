import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.ff_bokeh import BokehLayers, supervision
from src.ff_splat import LayeredFrame, integrate, relative_focus_weight
from src.mask_layers import harmonic, refine


class BokehLayersTest(unittest.TestCase):
    def test_order_and_gradients(self):
        model = BokehLayers()
        x = torch.randn(2, 16, 48, 40)
        x[:, :3] = torch.rand_like(x[:, :3])
        y = torch.zeros(2, 9, 48, 40)
        y[:, 3:5] = 1
        y[:, 2, 8:15] = 1
        y[:, 1, 8:15] = 1
        y[:, 6:] = 0.5
        pred = model(x)
        self.assertTrue(torch.all(pred["front"] > 0))
        self.assertTrue(torch.all(pred["front"] <= pred["rear"]))
        self.assertTrue(torch.all((pred["color"] >= 0) & (pred["color"] <= 1)))
        loss = supervision(pred, y)
        self.assertTrue(torch.isfinite(loss).all())
        loss[0].backward()
        self.assertTrue(torch.isfinite(model.u0[-1].weight.grad).all())

    def test_opacity_compositing(self):
        depth = torch.ones(6, 6)
        color = torch.full((6, 6, 3), 0.25)
        k = torch.tensor([[75.0, 0.0, 3.0], [0.0, 75.0, 3.0], [0.0, 0.0, 1.0]])
        frame = LayeredFrame(None, None, color, depth, depth * 4, torch.ones_like(color), k)

        def raster(scene, k, focus, offsets, *args, return_alpha=False, **kwargs):
            c = color[None].expand(len(offsets), 6, 6, 3)
            if return_alpha:
                return c * 0.8, torch.ones_like(c[..., 0]) * 0.8
            return torch.ones_like(c)

        with patch("src.ff_splat.raster", raster):
            centre = integrate(frame, 1.0, float("inf"), 1, diagnostics=True, gate_focus=True)
            self.assertTrue(torch.equal(centre["layers"], centre["plate"]))
            self.assertTrue(torch.equal(centre["gated"], centre["plate"]))
            self.assertFalse(bool(centre["weight"].any()))
            image = integrate(frame, 1.0, 1.4, 4, diagnostics=True, gate_focus=True)
            self.assertTrue(torch.allclose(image["layers"], color * 1.6))
            self.assertTrue(torch.allclose(image["plate"], color))
            self.assertTrue(torch.equal(image["gated"], image["plate"]))

    def test_relative_focus(self):
        front = torch.full((5, 5), 2.0)
        rear = torch.full_like(front, 4.0)
        self.assertAlmostEqual(float(relative_focus_weight(front, rear, 2.0)), 0.0)
        self.assertAlmostEqual(float(relative_focus_weight(front, rear, 4.0)), 1.0)
        self.assertAlmostEqual(float(relative_focus_weight(front, rear, 8 / 3)), 0.5)
        self.assertEqual(float(relative_focus_weight(front, front, 4.0)), 0.0)
        for focus in (1.0, 2.5, 3.5, 5.0):
            self.assertAlmostEqual(
                float(relative_focus_weight(front, rear, focus)),
                float(relative_focus_weight(2 * front, 2 * rear, 2 * focus)),
            )

    def test_identity_and_fallback(self):
        z = np.full((35, 35), 4.0, np.float32)
        ids = np.zeros(z.shape, np.int32)
        ids[8:27, 9:26] = 1
        fg = ids == 1
        z[fg] = 1.0
        result, _ = refine(z, ids)
        np.testing.assert_array_equal(z, result["depth"])
        np.testing.assert_allclose(result["rear"][fg], 4.0)
        # Missing anchors must not propagate zeros as legitimate depths.
        unknown = np.zeros_like(fg)
        unknown[1, 1] = unknown[-2, -2] = True
        anchors = np.zeros_like(fg)
        anchors[1, 2] = True
        v = harmonic(z, unknown, anchors)
        self.assertEqual(v[1, 1], 4.0)
        self.assertTrue(np.isnan(v[-2, -2]))

    def test_failed_thin_plane_retains_depth(self):
        labels = np.zeros((48, 48), np.int32)
        labels[:, 3] = 1
        depth = np.where(labels == 1, 1.0, 4.0).astype("f")
        output, entries = refine(depth, labels)
        self.assertEqual(entries[0]["fallback_front"], 48)
        np.testing.assert_array_equal(output["depth"], depth)


if __name__ == "__main__":
    unittest.main()
