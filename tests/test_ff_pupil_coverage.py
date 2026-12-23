"""Geometry checks for aperture-shifted sensor footprints."""

import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from route3_ff_query.angular_coverage import Mesh
from route3_ff_query.angular_targets import area_crop
from route3_ff_query.pupil_eval import render_views

from src.ff_optical_gs import Layers
from src.ff_query_surfaces import render


class Coverage(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "C++ reference unavailable")
    def test_visible_fraction_and_aperture_order(self):
        # A vertical front edge is at 256.375. The backing covers the
        # whole frame. A small opaque square nearer than both must win.
        with TemporaryDirectory() as folder:
            path = Path(folder)
            cpp = Path(__file__).resolve().parents[1] / "scripts/route3_ff_query/angular_raster.cpp"
            lib = path / "reference.so"
            subprocess.run(
                ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", str(cpp), "-o", str(lib)], check=True
            )
            scene = dict(
                intrinsics=np.array([[512, 0, 256], [0, 512, 256], [0, 0, 1.0]]),
                object_ids=np.arange(1, 4),
                triangle_object_id=np.repeat([1, 2, 3], 2),
                foreground_object_ids=np.array([1]),
                camera_c2w_opencv=np.tile(np.eye(4), (30, 1, 1)),
                object_world_matrices=np.tile(np.eye(4), (30, 3, 1, 1)),
            )
            for i, (z, x, y, w, h) in enumerate(
                [(2, -20, -10, 276.375, 551), (4, -3, -3, 518, 518), (1, 91.5, 91.5, 16, 16)], 1
            ):
                corners = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
                scene[f"object_{i}_vertices"] = np.column_stack(
                    [(corners - 256.0) * z / 512.0, np.full(4, z)]
                )
                scene[f"object_{i}_faces"] = np.array([[0, 1, 2], [2, 3, 0]], dtype="i")
            f = path / "fixture.npz"
            np.savez(f, **scene)
            mesh = Mesh(f, lib)
            pin = mesh.counts(8)
            self.assertEqual(tuple(pin[270, 255:258]), (64, 24, 0))
            self.assertEqual(tuple(pin[95, 90:93]), (64, 32, 0))
            self.assertEqual(int(mesh.counts(1)[270, 256]), 0)
            shift = 4.0 / 512.0
            for px in [-shift, shift]:
                same = mesh.counts(8, (px, 0.0), 2.0)
                np.testing.assert_array_equal(same[270], pin[270])
            far = mesh.counts(8, (shift, 0.0), 4.0)
            np.testing.assert_array_equal(far[270, :-1], pin[270, 1:])

    def test_area_loader_keeps_slots_and_flip(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            sub = root / "train/s"
            sub.mkdir(parents=True)
            a = np.indices((512, 512), sparse=True)
            chunk = ((a[0] + 2 * a[1] + np.arange(17)[:, None, None]) % 65).astype("u1")
            np.save(sub / "counts.npy", chunk)
            slots = [1, 3, 5, 7]
            center, views = area_crop(root, "s", (2, 6, 31, 7), slots)
            flip = chunk[:, 2:33, 6:37][:, ::-1, ::-1].transpose(0, 2, 1)
            np.testing.assert_array_equal(center, flip[0] / 64.0)
            np.testing.assert_array_equal(views[1], flip[[10, 12, 14, 16]] / 64.0)

    @unittest.skipUnless(os.environ.get("OPPO_TEST_GS_CUDA") == "1", "Optional GPU check")
    def test_integration_is_consistent(self):
        torch.manual_seed(37)
        x = torch.rand(1, 3, 24, 24, device="cuda")
        a = torch.rand_like(x[:, :1])
        d = torch.cat([a + 0.7, a - 0.2], 1)
        gs = torch.rand(1, 12, 24, 24, device="cuda") * 1.9 - 0.95
        layers = Layers(x * a, 1 - x, a, d, gs, torch.zeros_like(d))
        disk = x.new_tensor([[-0.2, 0.8], [0.6, 0.1], [0.2, -0.8], [-0.6, -0.1]])
        cmd = x.new_tensor([[1.0, 8.0], [0.0, 6.0]])
        for method in ("adaptive", "isotropic", "tangent"):
            colors = torch.stack([render_views(layers, method, c, disk)[0].mean(0) for c in cmd])
            actual = render(layers, cmd, disk, base_mode=method, chunk=8)
            torch.testing.assert_close(actual, colors, atol=2.0e-5, rtol=2.0e-5)
