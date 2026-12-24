"""Relief stays off the closed-aperture image, and mask corrections need depth evidence."""

import unittest

import numpy as np
import torch

from src.ff_alpha import distance
from src.ff_optical_gs import Layers
from src.ff_ownership import attached, enclosed, evidence, solid
from src.ff_relief import ReliefNet, apply, lens_scene, measured, predict


def scene(n=64):
    d = torch.cat([torch.ones(1, 1, n, n), torch.zeros(1, 1, n, n)], 1)
    colour = torch.rand(1, 3, n, n)
    return Layers(fg=colour, bg=colour.flip(-1), alpha=torch.ones(1, 1, n, n), d=d, gs=torch.zeros(1, 8, n, n), use=torch.ones(1, 1, n, n))


def dist(mask):
    return torch.as_tensor(distance(mask))[None, None]


class ReliefTest(unittest.TestCase):
    def test_relief_moves_only_the_front_depth_and_respects_the_backing(self):
        s = scene()
        out = apply(s, -3 * torch.ones(1, 1, 64, 64))
        for k in ("fg", "bg", "alpha", "gs", "use"):
            self.assertTrue(getattr(out, k) is getattr(s, k))
        self.assertTrue(torch.equal(out.d[:, 1:], s.d[:, 1:]))
        self.assertTrue((out.d[:, :1] >= s.d[:, 1:] + 0.0199).all())

    def test_focused_subject_is_the_deployed_plane_and_relief_returns_with_defocus(self):
        plane = scene()
        relief = apply(plane, 0.3 * torch.ones(1, 1, 64, 64))
        self.assertTrue(torch.equal(lens_scene(relief, plane, 1.0, 8.0).d, plane.d))
        self.assertTrue(torch.allclose(lens_scene(relief, plane, 0.5, 8.0).d, relief.d))
        self.assertTrue(torch.allclose(lens_scene(relief, plane, 1.0, 8.0, keep=0.0).d, relief.d))

    def test_rim_uses_interior_depth(self):
        mask = np.zeros((64, 64), bool)
        mask[12:52, 12:52] = True
        d = dist(mask)
        signed = torch.where(d > 2.5, 0.0, -8.0)  # the prior mixes in the backing at the rim
        _, _, cues = measured(signed, d, 8.0)
        self.assertTrue(cues[:, :1][(d > 0)].abs().max() < 1e-5)

    def test_untrained_network_keeps_the_plane(self):
        s = scene()
        mask = np.zeros((64, 64), bool)
        mask[12:52, 12:52] = True
        h, gate = predict(ReliefNet(), s, s.fg, torch.zeros(1, 1, 64, 64), dist(mask), 8.0, 8.0)
        self.assertTrue(h.shape == (1, 1, 64, 64) and gate.max() < 0.05 and h.abs().max() < 0.05)

    def test_mask_corrections_need_depth_and_leave_the_outline(self):
        mask = np.zeros((96, 96), bool)
        mask[16:80, 16:80] = True
        d = dist(mask)
        v = torch.where(d > 0, 0.0, -1.0)
        v[..., 40:52, 40:52] = -1.0
        leave, join = evidence(v, d)
        self.assertTrue(leave[0, 0, 45, 45] and not leave[0, 0, 24, 24] and not join[0, 0, 5, 5])
        # No local step, no evidence.
        self.assertFalse(evidence(0.05 * v, d)[0].any())
        gone = torch.zeros(1, 1, 96, 96, dtype=torch.bool)
        gone[..., 40:52, 40:52] = True
        gone[..., 16:26, 30:40] = True
        kept = enclosed(gone, d)[0, 0]
        self.assertTrue(kept[45, 45] and not kept[20, 35])
        line = torch.zeros_like(gone)
        line[..., 30, 20:60] = True
        self.assertTrue(not solid(line).any() and solid(gone)[0, 0, 45, 45])

    def test_additions_grow_out_of_the_subject(self):
        mask = np.zeros((96, 96), bool)
        mask[30:60, 30:60] = True
        added = torch.zeros(1, 1, 96, 96, dtype=torch.bool)
        added[..., 60:80, 40:43] = True
        added[..., 5:10, 5:10] = True
        added[..., 29, 30:60] = True
        kept = attached(added, dist(mask))[0, 0]
        self.assertTrue(kept[70, 41] and not kept[7, 7] and not kept[29, 35])


if __name__ == "__main__":
    unittest.main()
