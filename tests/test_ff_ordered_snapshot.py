"""Four-plane snapshot and window handling, including older LocalGS formats."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.ff_context_gs import insert
from src.ff_gs_scene import LocalGS
from src.ff_optical_gs import Layers
from src.ff_quadrature import pupil
from src.ff_signed_layers import OrderedGaussians, optical
from src.ff_signed_observations import FEATURES
from src.ff_surface_video import clip_order, render_byte


class OrderedSnapshotTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)

    @staticmethod
    def sample(device="cpu"):
        model = OrderedGaussians().to(device)
        sensor = torch.randint(256, (1, FEATURES, 64, 80), device=device, dtype=torch.uint8)
        state = model(sensor)
        ref = state.central()
        a = state.alpha[1]
        d = torch.cat((torch.ones_like(a), torch.zeros_like(a)), 1)
        base = Layers(a * ref, ref, a, d, ref.new_zeros(1, 12, 64, 80), d * 0)
        gate = torch.zeros_like(a)
        gate[:, :, 18:44, 23:54] = 1
        merged = insert(base, state, gate, 0.7)
        return sensor, state, base, gate, merged

    @torch.no_grad()
    def test_roundtrip(self):
        _, _, base, gate, merged = self.sample()
        old = LocalGS.encode(base, filtered=True)
        scene = LocalGS.ordered(merged, original=base, gate=gate)
        keep = (gate == 0).flatten()
        for k in ("mean", "density", "covariance"):
            for key in ("front", "rear"):
                a, b = [getattr(getattr(m, key), k)[keep] for m in (old, scene)]
                torch.testing.assert_close(a, b, atol=0, rtol=0)
        with tempfile.TemporaryDirectory() as tmp:
            for index, item in enumerate((old, scene)):
                path = Path(tmp) / f"scene-{index}.npz"
                item.store(path)
                copy = LocalGS.load(path, "cpu")
                self.assertEqual(copy.middle is not None, index == 1)
                for key in ("front", "rear", "blocker", "middle"):
                    part = getattr(item, key)
                    if part is None:
                        continue
                    for k, value in vars(part).items():
                        torch.testing.assert_close(value, getattr(getattr(copy, key), k), atol=0, rtol=0)
                with self.assertRaises(FileExistsError):
                    copy.store(path)

    def test_long_context(self):
        class Context:
            def __call__(self, x, a):
                return x[:, :, :4].float() / 255

        v = np.arange(47, dtype="uint8")
        rgb = np.broadcast_to(v[:, None, None, None], (47, 720, 1280, 3))
        z = np.ones((47, 720, 1280), "uint8") * 50
        y = clip_order(Context(), rgb, z, np.ones_like(z, bool), "cpu")
        self.assertEqual(len(y), 47)
        np.testing.assert_array_equal((255 * y[:, 0, 0, 0]).round().numpy(), v)
        self.assertTrue((y[:, 3] == 0).all())

    @unittest.skipUnless(os.getenv("OPPO_TEST_GS_CUDA") == "1", "explicit GPU required")
    @torch.no_grad()
    def test_physical_export(self):
        x, state, base, gate, inserted = self.sample("cuda")
        disk = pupil(8, 1.0, device="cuda", dtype=torch.float32, scheme="split")
        norm = float((2 * disk.square().sum(1).mean()).sqrt())
        for s, extra in ((state, {}), (inserted, dict(original=base, gate=gate))):
            gs = LocalGS.ordered(s, **extra)
            with tempfile.TemporaryDirectory() as tmp:
                file = Path(tmp) / "scene.npz"
                gs.store(file)
                replay = LocalGS.load(file)
            for focus in (0.0, 0.57, 1.0):
                for radius in (0.0, 3.4, 6.4):
                    im = render_byte(replay, disk, focus, radius)
                    if radius == 0.0:
                        np.testing.assert_array_equal(im, x[0, :3].permute(1, 2, 0).cpu().numpy())
                    else:
                        value, _ = optical(s, disk * radius, focus, prefilter_scale=1.35 / norm)
                        rgb = (value[0].permute(1, 2, 0) * 255 + 0.5).byte().cpu().numpy()
                        self.assertLessEqual(int(abs(rgb.astype("i") - im).max()), 1)


if __name__ == "__main__":
    unittest.main()
