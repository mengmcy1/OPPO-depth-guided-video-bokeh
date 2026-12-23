import unittest
from types import SimpleNamespace

import numpy as np
import torch

from src.ff_cross_step import along_edge, detect
from src.ff_depth_step import StepHead
from src.ff_step_layers import propose


class CrossingTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.image = torch.zeros(1, 3, 88, 104)
        self.image[:, :, :, :52] = 0.85
        self.guide = torch.zeros(1, 1, 88, 104) - 9.0
        self.guide[:, :, :, :52] = 5.0
        self.mask = torch.zeros_like(self.guide, dtype=torch.bool)
        self.net = StepHead().eval()

    def fit(self, z, extra):
        return propose(self.image, z, self.mask, 20.0, self.net, crossing=extra)

    @torch.no_grad()
    def test_new_zone_does_not_move_the_old_zone(self):
        self.assertIsNone(self.fit(self.guide, False))
        hit = self.fit(self.guide, True)
        self.assertIsNotNone(hit)
        self.assertGreater(float(hit.support[0, 0, 44, 52]), 0.95)
        self.assertIsNotNone(self.fit(self.guide - 5.0, False))
        self.assertIsNone(self.fit(self.guide - 5.0, True))
        self.assertIsNone(self.fit(self.guide * 0.0, True))

    @torch.no_grad()
    def test_matte_and_existing_overlay_protection(self):
        h, w = self.guide.shape[-2:]
        x = (self.image[0].permute(1, 2, 0) * 255).byte().numpy()
        z = self.guide[0, 0].numpy() * 0.05 + 0.5
        base = SimpleNamespace(alpha=torch.zeros_like(self.guide), blocker=None)
        args = (x, z, 0.5, np.zeros((h, w), bool), base, (self.net, None), 20.0, 20.0)
        previous = SimpleNamespace(roi=(slice(30, 52), slice(26, 88)), active=torch.ones(22, 62))
        hit, _ = detect(*args, previous_patch=previous)
        self.assertEqual(float(hit.support[0, 0, 40, 52]), 0.0)
        self.assertGreater(float(hit.support[0, 0, 13, 52]), 0.0)
        base.alpha.fill_(1.0)
        self.assertIsNone(detect(*args)[0])

    def test_evidence_cannot_jump_to_a_disconnected_edge(self):
        sites = torch.zeros_like(self.mask)
        sites[..., 6:80, 30:32] = True
        sites[..., 6:80, 36:38] = True
        score = torch.zeros_like(self.guide)
        score[..., 22:40, 30:32] = 1
        p = SimpleNamespace(
            edge=sites,
            near=score * 0 + 6,
            far=score * 0 - 6,
            jump=score * 0 + 12,
            learned=score,
            support=score * 0 + 1,
        )
        bridge = along_edge(p)
        self.assertGreater(float(bridge[0, 0, 41, 30]), 0.90)
        self.assertTrue((bridge[..., 36:38] == 0).all())
        # A different near plateau terminates propagation along the edge.
        p.near[..., 41:48, 30:32] = 20
        self.assertEqual(float(along_edge(p)[0, 0, 41, 30]), 0.0)


if __name__ == "__main__":
    unittest.main()
