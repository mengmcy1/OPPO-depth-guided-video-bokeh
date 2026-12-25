import unittest

import torch

from src.ff_background_match import credible
from src.ff_contour import ContourNet, agree, attached, local_error, measured_cover, opacity_error
from src.ff_optical_gs import Layers, display
from src.ff_outline_metrics import hardened

H = W = 128


def scene(width=12.0, seed=0, plain=False):
    """A soft rim over textured scenery that four of eight candidates show correctly."""
    g = torch.Generator().manual_seed(seed)
    x = torch.arange(W).float().expand(H, W)[None, None]
    distance = x - 64
    alpha = ((distance + width / 2) / width).clamp(0, 1)
    ground = 0.2 + 0.3 * torch.rand(1, 3, H, W, generator=g)
    if plain:
        ground = ground.mean((-2, -1), keepdim=True).expand(1, 3, H, W)
    subject = torch.tensor([0.9, 0.7, 0.5])[None, :, None, None].expand(1, 3, H, W)
    raw = alpha * subject + (1 - alpha) * ground
    hard = (distance > 0).float()
    fg = torch.minimum((raw - (1 - hard) * raw).clamp_min(0), hard)
    layers = Layers(fg, raw.clone(), hard, torch.cat([torch.ones_like(alpha), torch.zeros_like(alpha)], 1), torch.zeros(1, 12, H, W), torch.zeros(1, 2, H, W))
    bank = torch.zeros(1, 8, 10, H, W)
    bank[:, :, :3] = 255 * display(ground)[:, None]
    bank[:, 4:, :3] = 255 * torch.rand(1, 4, 3, H, W, generator=g)
    bank[:, :, 5] = 200
    return layers, alpha, raw, ground, distance, bank


def net(bound=0.0):
    torch.manual_seed(1)
    n = ContourNet(evidence=True, bound=bound).eval()
    for m in (n.head, n.pick):
        torch.nn.init.normal_(m.weight, 0, 0.5)
    return n


class Evidence(unittest.TestCase):
    def arguments(self, raw, distance, bank):
        return display(raw), distance / 10, distance, torch.tensor([[0.2, 0.5]])[..., None, None], bank, 6.4

    @torch.no_grad()
    def test_rejected_candidates_have_no_influence(self):
        s, _, raw, _, distance, bank = scene()
        keep = credible(display(raw), bank, distance).flatten()
        self.assertEqual(keep.tolist(), [1.0] * 4 + [0.0] * 4)
        other = bank.clone()
        other[:, 4:, :3] = other[:, 4:, :3].flip(-2)
        n = net()
        a, b = (n.revise(s, *self.arguments(raw, distance, v)) for v in (bank, other))
        for k in ("alpha", "bg", "fg", "d"):
            self.assertTrue(torch.equal(getattr(a, k), getattr(b, k)), k)

    @torch.no_grad()
    def test_decisions_follow_the_better_measured_neighbours(self):
        distance = (torch.arange(24).float() - 12.5).expand(24, 24)[None, None]
        values, error = torch.zeros(1, 6, 24, 24), torch.full((1, 1, 24, 24), 0.1)
        values[..., 10, 8] = 1.0
        out = agree(values, error, distance)
        self.assertAlmostEqual(float(out[0, 0, 10, 9]), 1 / 25, places=5)
        error[..., 10, 8] = 5.0  # a decision that rests on nothing does not spread
        self.assertLess(float(agree(values, error, distance)[0, 0, 10, 9]), 1e-3)
        inside = distance >= 2
        noisy = torch.rand(1, 6, 24, 24)
        self.assertTrue(torch.equal(agree(noisy, error, distance)[inside.expand_as(noisy)], noisy[inside.expand_as(noisy)]))

    @torch.no_grad()
    def test_calm_changes_opacity_only_and_keeps_the_picture(self):
        s, _, raw, _, distance, bank = scene()
        n = net(bound=1.0)
        a = n.revise(s, *self.arguments(raw, distance, bank))
        n.calm = True
        b = n.revise(s, *self.arguments(raw, distance, bank))
        self.assertTrue(torch.equal(a.d, b.d))
        self.assertTrue(torch.equal(a.alpha[distance >= 2], b.alpha[distance >= 2]))
        self.assertGreater(float((a.alpha - b.alpha).abs().max()), 0.0)
        torch.testing.assert_close(b.fg + (1 - b.alpha) * b.bg, raw, atol=2e-6, rtol=0)

    @torch.no_grad()
    def test_opacity_of_a_soft_rim_is_measured(self):
        _, alpha, raw, ground, _, _ = scene()
        subject = torch.tensor([0.9, 0.7, 0.5])[None, :, None, None].expand_as(raw)
        found = measured_cover(raw, subject, ground, (alpha > 0.5).float())
        self.assertLess(float((found - alpha).abs().max()), 0.05)

    @torch.no_grad()
    def test_the_switch_replaces_a_hard_mask_by_the_measured_opacity(self):
        s, alpha, raw, _, distance, bank = scene(24.0)
        n = net()
        for m in (n.head, n.pick):
            torch.nn.init.zeros_(m.weight)
        args = self.arguments(raw, distance, bank)
        n.head.bias[:] = torch.tensor([0.0, 0, 0, -5, 5, 5])
        inner = (..., slice(40, -40), slice(46, 82))
        before, after = ((v.alpha - alpha)[inner].abs().mean() for v in (s, n.revise(s, *args)))
        self.assertGreater(float(before), 0.15)
        self.assertLess(float(after), 0.04)

    @torch.no_grad()
    def test_a_solid_interior_cannot_be_opened_without_evidence(self):
        s, _, raw, _, distance, bank = scene()
        n = net()
        torch.nn.init.zeros_(n.head.weight)
        n.head.bias[:] = torch.tensor([0.0, 0, -9, 0, -9, 0])
        out = n.revise(s, *self.arguments(raw, distance, bank))
        self.assertGreater(float(out.alpha[s.alpha == 1].min()), 0.95)

    @torch.no_grad()
    def test_the_error_grows_when_the_colours_are_alike_or_the_backing_is_unsure(self):
        flat = lambda v: torch.full((1, 3, 32, 32), v)
        zero, half = torch.zeros(1, 1, 32, 32), torch.full((1, 1, 32, 32), 0.5)
        error = lambda f, b, raw, v=zero: float(opacity_error(flat(raw), flat(f), flat(b), half, zero, v).mean())
        clear, alike, unsure, other = error(0.6, 0.2, 0.4), error(0.24, 0.2, 0.22), error(0.6, 0.2, 0.4, zero + 0.02), error(0.6, 0.2, 0.9)
        self.assertLess(clear, 0.02)
        self.assertGreater(alike, 8 * clear)
        self.assertGreater(unsure, 5 * clear)
        self.assertGreater(other, 5 * clear)

    @torch.no_grad()
    def test_a_good_measurement_leaves_little_room_for_the_free_correction(self):
        s, _, raw, _, distance, bank = scene(24.0, plain=True)
        args, moved = self.arguments(raw, distance, bank), []
        for bound in (0.0, 1.0):
            n = net(bound)
            for m in (n.head, n.pick):
                torch.nn.init.zeros_(m.weight)
            n.head.bias[:] = torch.tensor([0.0, 0, 5, -5, 5, 5])
            out = n.revise(s, *args)
            moved.append(float((out.alpha - n.measured)[..., 40:-40, 56:72].abs().mean()))
        self.assertGreater(moved[0], 0.2)
        self.assertLess(moved[1], 0.4 * moved[0])

    def test_opacity_grows_out_of_the_subject_but_makes_no_islands(self):
        old, new = torch.zeros(1, 1, 40, 80), torch.zeros(1, 1, 40, 80)
        old[..., :20] = 1
        new[..., :20], new[..., 20:32], new[..., 50:60] = 0.9, 0.6, 0.8
        out = attached(old, new)
        torch.testing.assert_close(out[..., :32], new[..., :32])
        self.assertEqual(float(out[..., 33:].abs().max()), 0.0)

    @torch.no_grad()
    def test_local_error_separates_good_and_broken_candidates(self):
        _, _, raw, _, distance, bank = scene()
        c = bank / 255
        level = local_error(c[:, :, :3], (c[:, :, 5:6] > 0).float(), display(raw), (distance < -7).float())
        self.assertLess(float(level[:, :4, :, :, :60].max()), 0.03)
        self.assertGreater(float(level[:, 4:, :, 20:-20, 20:60].min()), 0.08)

    @torch.no_grad()
    def test_backing_never_leaves_the_observed_colours(self):
        s, _, raw, _, distance, bank = scene()
        n = net()
        _, weights, colours = n(s, *self.arguments(raw, distance, bank))
        self.assertEqual(n.head.out_channels, 6)
        torch.testing.assert_close(weights.sum(1), torch.ones_like(weights[:, 0]))
        self.assertLess(float(weights[:, 5:].max()), 1e-6)
        self.assertEqual(colours.shape[1], 8)

    @torch.no_grad()
    def test_hardened_rims_are_counted(self):
        s, alpha, raw, ground, distance, _ = scene(16.0)
        smooth = torch.full_like(raw, 0.3)
        subject = torch.tensor([0.9, 0.7, 0.5])[None, :, None, None].expand_as(raw)
        image = alpha * subject + (1 - alpha) * smooth
        cut = torch.where(distance > 0, subject, smooth)
        self.assertGreater(hardened(cut, image, distance)[0], 0.9)
        self.assertEqual(hardened(image, image, distance)[0], 0.0)


if __name__ == "__main__":
    unittest.main()
