import unittest

import torch

from src.ff_background_store import BackgroundStore, carry, pixels, solve_motion, spacing, splat

H, W = 96, 128


def scene(shift, *, boxes=True):
    """A slope with boxes on it, seen by a camera that moves sideways. Disparity grows downwards."""
    q = torch.linspace(0.1, 0.6, H).view(H, 1).expand(H, W).clone()
    if boxes:
        q[10:40, 20:50] = 0.55
        q[50:90, 80:110] = 0.15
    flow = torch.stack([shift * q, torch.zeros_like(q)], -1).double()
    return q, flow


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class Store(unittest.TestCase):
    def test_motion_moves_every_depth_by_its_own_parallax(self):
        q, flow = scene(10.0)
        uv = pixels(H, W, "cpu")
        _, there, cover = splat(uv + flow, q, q[None], torch.ones(H, W, dtype=torch.bool), (H, W))
        motion = solve_motion(q, torch.where(cover > 0.3, there, q), flow, torch.ones(H, W), uv, stride=3)
        for depth in (0.1, 0.35, 0.6, 0.9):  # the last one was never seen
            moved, d, front = carry(motion, uv, torch.full((H, W), depth))
            self.assertLess(float((moved - uv - torch.tensor([10.0 * depth, 0.0])).abs().max()), 0.1)
            self.assertTrue(bool(front.all()))
        flat = solve_motion(q, q, flow, torch.ones(H, W), uv, stride=3, planar=True)
        moved = [carry(flat, uv, torch.full((H, W), d))[0] for d in (0.1, 0.9)]
        torch.testing.assert_close(*moved)

    def test_a_moving_object_does_not_disturb_the_motion(self):
        q, flow = scene(8.0)
        flow[30:60, 40:70] += 15
        motion = solve_motion(q, q, flow, torch.ones(H, W), pixels(H, W, "cpu"), stride=3)
        moved, _, _ = carry(motion, pixels(H, W, "cpu"), q)
        self.assertLess(float((moved - pixels(H, W, "cpu") - scene(8.0)[1]).abs().median()), 0.05)

    def test_open_ground_does_not_throw_other_depths_away(self):
        q, flow = scene(10.0, boxes=False)
        uv = pixels(H, W, "cpu")
        motion = solve_motion(q, q, flow, torch.ones(H, W), uv, stride=3)
        self.assertLess(float((carry(motion, uv, q)[0] - uv - flow).abs().max()), 0.1)
        for depth in (0.0, 1.0):
            self.assertLess(float((carry(motion, uv, torch.full((H, W), depth))[0] - uv).abs().max()), 20.0)

    def test_without_support_there_is_no_motion(self):
        q, flow = scene(8.0)
        self.assertIsNone(solve_motion(q, q, flow, torch.zeros(H, W), pixels(H, W, "cpu"), stride=3))

    def test_splat_keeps_colours_and_puts_the_near_surface_first(self):
        uv = pixels(H, W, "cpu")
        image, keep = torch.rand(3, H, W), torch.ones(H, W, dtype=torch.bool)
        value, d, cover = splat(uv, torch.full((H, W), 0.3), torch.full((3, H, W), 0.4), keep, (H, W))
        torch.testing.assert_close(value, torch.full_like(value, 0.4))
        self.assertGreater(float(cover[2:-2, 2:-2].min()), 0.8)
        both = torch.cat([uv, uv]), torch.cat([torch.full((H, W), 0.2), torch.full((H, W), 0.8)])
        value, _, _ = splat(*both, torch.cat([torch.zeros(3, H, W), torch.ones(3, H, W)], 1), torch.cat([keep, keep]), (H, W))
        self.assertGreater(float(value.min()), 0.99)
        self.assertEqual(tuple(image.shape), (3, H, W))

    def test_spacing_counts_pixels_from_the_subject(self):
        mask = torch.zeros(20, 20, dtype=torch.bool)
        mask[:, :5] = True
        self.assertEqual(spacing(mask)[10, 3:16].tolist(), [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8])

    def store(self, colours, masks):
        s = BackgroundStore.__new__(BackgroundStore)
        s.rgb, s.mask = (255 * colours).round().byte().cuda(), masks.cuda()
        s.q = torch.full((len(colours), H, W), 0.2).cuda()
        s.step, s.uv = 4, pixels(H, W, "cuda")
        s.motion = {(a, b): torch.eye(4, device="cuda", dtype=torch.float64) for a in range(len(colours)) for b in (a - 4, a + 4) if 0 <= b < len(colours)}
        return s

    def test_a_clean_view_beats_a_recent_one_next_to_the_subject(self):
        ground = torch.rand(3, H, W) * 0.5
        colours, masks = ground.expand(13, 3, H, W).clone(), torch.zeros(13, H, W, dtype=torch.bool)
        masks[8, :, 40:80] = True
        masks[4, :, 40:60] = True
        colours[4, :, :, 60:62] = 1.0  # subject colour that leaked over its outline
        masks[12, :, 40:80] = True
        colour, _, trust = self.store(colours, masks).recall(8, slots=1)
        self.assertGreater(float(trust[0, 20:70, 41:79].min()), 0.3)
        self.assertLess(float((colour[0, :, 20:70, 60:62].cpu() - ground[:, 20:70, 60:62]).abs().max()), 0.1)

    def test_what_was_never_seen_stays_empty(self):
        colours, masks = torch.rand(3, H, W).expand(9, 3, H, W), torch.zeros(9, H, W, dtype=torch.bool)
        masks[:, :, 40:80] = True
        bank = torch.zeros(1, 2, 10, H, W, device="cuda")
        s = self.store(colours, masks)
        _, _, trust = s.recall(4)
        self.assertEqual(float(trust[:, :, 42:78].max()), 0.0)
        extra = s.candidates(4, bank)
        self.assertEqual(tuple(extra.shape), (1, 2, 10, H, W))
        self.assertEqual(float(extra[0, :, 5, :, 42:78].max()), 0.0)


if __name__ == "__main__":
    unittest.main()
