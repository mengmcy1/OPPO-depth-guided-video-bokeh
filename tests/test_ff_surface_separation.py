import unittest

import torch

from src.ff_optical_gs import Layers
from src.ff_shutter import feasible
from src.ff_surface_separation import repaint, required, separate


class SeparationTest(unittest.TestCase):
    def test_lower_bound(self):
        torch.manual_seed(114)
        fg = torch.rand(1, 3, 17, 18)
        bg = torch.rand_like(fg)
        alpha = torch.rand(1, 1, 17, 18)
        raw = fg * alpha + (1 - alpha) * bg
        need = required(raw, bg)
        self.assertTrue((need <= alpha + 1.0e-5).all())
        self.assertTrue((required(bg, bg) == 0).all())
        self.assertTrue((required(torch.zeros_like(fg), torch.ones_like(fg)) == 1).all())
        back, _ = feasible(raw, bg, need)
        torch.testing.assert_close(back, bg, atol=2.0e-4, rtol=1.0e-4)

    def test_reassign(self):
        bg = torch.ones(1, 3, 64, 80) * 0.9
        post = bg.new_zeros(1, 1, 64, 80)
        post[:, :, :, 29:51] = 0.96
        raw = bg.clone()
        raw[:, :, :, 29:51] = 0.015
        b, top = feasible(raw, bg, post)
        d = torch.ones_like(bg[0, 0])
        scene = Layers(
            torch.zeros_like(b), b, torch.zeros_like(post), d, d, d, blocker=(torch.cat([top, post], 1)[0], d)
        )
        proposal = separate(scene)
        self.assertIs(proposal.blocker[1], d)
        torch.testing.assert_close(proposal.pinhole(), raw)
        self.assertGreater(float(proposal.bg.mean()), float(b.mean()))
        same = repaint(scene, post, bg, post < 0)
        torch.testing.assert_close(same.bg, b)
        torch.testing.assert_close(same.pinhole(), raw)


if __name__ == "__main__":
    unittest.main()
