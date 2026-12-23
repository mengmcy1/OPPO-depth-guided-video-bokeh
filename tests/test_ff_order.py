"""Physical controls for the new train and dev generators."""

import unittest

import torch
from route3_ff_query.order_scene import motion, pull, resolve, samples


class ChangedOrderTest(unittest.TestCase):
    def test_identity_switch(self):
        # Pixel 1 is half exposed to a green post. Opaque red actor, blue sky.
        actor = torch.tensor([1.0, 0.0, 0.0, 1.0])[None, :, None, None].expand(2, -1, -1, -1)
        post = torch.tensor([0.0, 0.5, 0.0, 0.5])[None, :, None, None].expand_as(actor)
        back = torch.tensor([0.0, 0.0, 1.0])[None, :, None, None].expand(2, -1, -1, -1)
        img, w = resolve(actor, [post], back, [torch.tensor([1.0, 0.0])[:, None, None, None]])
        torch.testing.assert_close(img[:, :, 0, 0], torch.tensor([[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]]))
        torch.testing.assert_close(w[:, :, 0, 0], torch.tensor([[0.5, 0.5, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]))

    def test_two_depths(self):
        for a, b, c in ((0.17, 0.6, 0.4), (1.0, 0.0, 0.0), (0.0, 1.0, 1.0)):
            post = lambda z: torch.tensor([0.0, z, 0.0, z])[None, :, None, None]
            actor = torch.tensor([a, 0.0, 0.0, a])[None, :, None, None]
            sky = torch.tensor([0.0, 0.0, 1.0])[None, :, None, None]
            rgb, w = resolve(actor, [post(b), post(c)], sky, [torch.ones(1), torch.zeros(1)])
            truth = torch.tensor([a * (1 - b), b, c * (1 - a) * (1 - b), (1 - c) * (1 - a) * (1 - b)])
            torch.testing.assert_close(w.flatten(), truth)
            torch.testing.assert_close(rgb.flatten(), torch.stack([truth[0], truth[1] + truth[2], truth[3]]))
            torch.testing.assert_close(w.sum(), torch.tensor(1.0))

    def test_center_and_lens(self):
        for kind in ("weave", "return"):
            x, d, s = motion({"kind": kind, "dz": 0.4, "direction": 1}, torch.tensor([-8.0, 0.0, 8.0]))
            self.assertTrue(d[0] < 1 < d[2])
            self.assertAlmostEqual(d[1].item(), 1.0)
            self.assertEqual(bool(x[0] * x[2] < 0), kind == "weave")
            self.assertTrue(s[0] < s[1] < s[2])
        self.assertEqual([pull(i) for i in (0, 4, 12, 20, 24)], [0.0, 0.0, 0.5, 1.0, 1.0])
        u = samples(256)
        self.assertLessEqual(u[:, :2].norm(dim=1).max().item(), 1.0)
        self.assertLessEqual(u[:, 2].abs().max().item(), 0.5)
        torch.testing.assert_close(u, samples(256))


if __name__ == "__main__":
    unittest.main()
