"""Invariants for paired real contour probes. No model weights required."""
import unittest
from dataclasses import replace

import numpy as np
import torch

from route3_ff_query.edge_control import background_votes, reassign
from route3_ff_query.edge_opening import enclosed
from route3_ff_query.edge_score import residual
from route3_ff_query.edge_trace import crossed, read_query, restrict_growth
from src.ff_edge_repair import SELECTED, colour_conflict, donor_evidence, repair_scene
from src.ff_exposure_query import ExposureQuery
from src.ff_optical_gs import Layers
from src.ff_shutter import feasible


def plate(n):
    alpha = torch.full((1, 1, n, n), 0.3)
    rgb = torch.rand((1, 3, n, n))
    return Layers(rgb * alpha, rgb, alpha, torch.zeros(1, 2, n, n),
                  torch.zeros(1, 12, n, n), torch.ones(1, 2, n, n))


class EdgeTrace(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(314)

    def test_crossed_reconstructs_input_and_retains_geometry_choices(self):
        base = plate(5)
        color = torch.rand_like(base.bg)
        alpha = torch.rand_like(base.alpha)
        bg, fg = feasible(base.pinhole(), color, alpha)
        new = replace(base, bg=bg, fg=fg, alpha=alpha, d=base.d + 0.5, gs=base.gs - 0.2)
        for bits in range(16):
            scene = crossed(base, new, color, bits)
            torch.testing.assert_close(scene.pinhole(), base.pinhole())
            torch.testing.assert_close(scene.alpha, new.alpha if bits & 1 else base.alpha)
            torch.testing.assert_close(scene.d, new.d if bits & 4 else base.d)
            torch.testing.assert_close(scene.gs, new.gs if bits & 8 else base.gs)
            self.assertTrue(torch.all(scene.fg <= scene.alpha + 1e-6))

    def test_guard_does_not_flatten_or_duplicate_the_nearest_blocker(self):
        base = plate(5)
        alpha = torch.full_like(base.alpha, 0.6)
        alpha[:, :, 0] = 0.1
        wanted = torch.full_like(base.bg, 0.5)
        bg, fg = feasible(base.pinhole(), wanted, alpha)
        block = torch.full((4, 5, 5), 0.1)
        block[-1] = 0.4
        base.blocker = (block, torch.ones(5, 5))
        new = replace(base, alpha=alpha, bg=bg, fg=fg)
        dist = torch.tensor([-4., -3., -2., -1., 1.]).expand_as(alpha)
        result = restrict_growth(base, new, wanted, dist)
        torch.testing.assert_close(result.alpha[0, 0, 1], torch.tensor([.3, .3, .45, .6, .6]))
        torch.testing.assert_close(result.alpha[:, :, 0], alpha[:, :, 0])
        torch.testing.assert_close(result.pinhole(), base.pinhole())
        self.assertIs(result.blocker, base.blocker)

    @torch.no_grad()
    def test_recovered_query_parameters_and_no_hook_left_behind(self):
        net = ExposureQuery().eval()
        base = plate(32)
        x = torch.randint(0, 256, (1, 5, 32, 32), dtype=torch.uint8)
        bank = torch.randint(1, 256, (1, 8, 10, 32, 32), dtype=torch.uint8)
        bank[:, :, 5, :, :4] = 0
        revised, preferred, fields = read_query(net, base, x, bank)
        self.assertEqual(len(net.fuse[-1]._forward_hooks), 0)
        fixed = net(base, x, bank, mode="fixed_coverage")[0]
        frozen = crossed(base, revised, preferred, 14)
        torch.testing.assert_close(frozen.fg, fixed.fg)
        torch.testing.assert_close(frozen.bg, fixed.bg)
        torch.testing.assert_close(revised.alpha[..., :4], base.alpha[..., :4])
        self.assertEqual(fields["available"][..., :4].count_nonzero().item(), 0)

    def test_local_detail_is_signed(self):
        x = np.full((21, 21, 3), 120, np.uint8)
        x[5, 5] = 15
        x[16, 16] = 230
        h = residual(x, 1.15)
        self.assertLess(h[5, 5], -80)
        self.assertGreater(h[16, 16], 80)

    def test_diagonal_opening_depends_on_background_connectivity(self):
        m = np.zeros((7, 7), bool)
        m[1:6, 1:6] = True
        m[2:5, 2:5] = False
        self.assertEqual(int(enclosed(m)[0].sum()), 9)
        m[1, 1] = False
        self.assertEqual(int(enclosed(m, 4)[0].sum()), 9)
        self.assertFalse(enclosed(m, 8)[0].any())
        m[1, 3] = False
        self.assertFalse(enclosed(m, 4)[0].any())

    def test_two_motion_hypotheses_do_not_give_two_time_votes(self):
        x = torch.full((1, 5, 8, 8), 100, dtype=torch.uint8)
        bank = torch.full((1, 8, 10, 8, 8), 100, dtype=torch.uint8)
        bank[:, 2:, 5] = 0
        self.assertFalse(background_votes(x, bank).any())
        self.assertFalse(donor_evidence(x, bank).any())
        bank[:, 3, 5] = 1
        self.assertTrue((background_votes(x, bank) == 1).all())
        self.assertTrue((donor_evidence(x, bank) == 1).all())
        bank[:, 3, 3] = 230
        self.assertFalse(background_votes(x, bank).any())
        self.assertFalse(donor_evidence(x, bank).any())

    def test_repair_separates_growth_and_thin_background(self):
        size = 64
        m = np.zeros((1, size, size), bool)
        m[:, 25:50, 20:44] = True
        m[:, 8:25, 30:33] = True
        q = np.full((size, size), .1, "f")
        q[m[0]] = .9
        x = torch.full((1, 5, size, size), 100, dtype=torch.uint8)
        bank = torch.full((1, 8, 10, size, size), 100, dtype=torch.uint8)
        base = plate(size)
        base.alpha.fill_(0)
        base.alpha[:, :, :20] = .7
        original = base.bg
        base.fg = base.alpha * original
        a = base.alpha.clamp_min(.05)
        state = replace(base, alpha=a, fg=a * original)

        def result(z, witnesses):
            return repair_scene(base, state, m, z, .9, 6.4, 0, SELECTED, x=x, bank=witnesses)

        fixed = result(q, bank)
        self.assertEqual(fixed.alpha[0, 0, 14, 27].item(), 0)
        self.assertEqual(fixed.alpha[0, 0, 36, 16].item(), 0)
        self.assertEqual(fixed.alpha[0, 0, 36, 19], state.alpha[0, 0, 36, 19])
        np.testing.assert_array_equal(fixed.alpha[0, 0].numpy()[m[0]], state.alpha[0, 0].numpy()[m[0]])
        torch.testing.assert_close(fixed.pinhole(), state.pinhole())
        self.assertIs(fixed.gs, state.gs)
        self.assertIs(fixed.d, state.d)
        self.assertTrue(torch.equal(result(np.full_like(q, .9), bank).alpha, state.alpha))
        bank[:, 2:, 5] = 0
        self.assertEqual(result(q, bank).alpha[0, 0, 14, 27], state.alpha[0, 0, 14, 27])

    def test_colour_check_can_explain_consistent_foreground(self):
        base = plate(32)
        base.alpha.fill_(1)
        base.fg.fill_(.5)
        state = replace(base, alpha=base.alpha * .03, fg=base.fg * .03)
        conflict = colour_conflict(base, state, torch.ones_like(base.alpha)*5)
        self.assertLess(float(conflict.max()), 1e-5)
        # Without interior donors the candidate cannot vouch for its own colour.
        self.assertTrue(torch.all(colour_conflict(base, state, -base.alpha) == 1))

    def test_radiance_transfer_keeps_pinhole_with_opaque_foreground(self):
        scene = plate(6)
        scene = replace(scene, alpha=torch.ones_like(scene.alpha), fg=torch.rand_like(scene.fg))
        gate = torch.rand_like(scene.alpha)
        gate[..., :2] = 0
        gate[..., -2:] = 1
        output = reassign(scene, gate)
        torch.testing.assert_close(output.pinhole(), scene.pinhole())
        torch.testing.assert_close(output.bg[..., :2], scene.bg[..., :2])
        torch.testing.assert_close(output.bg[..., -2:], scene.fg[..., -2:])
        self.assertTrue((output.alpha <= scene.alpha).all())
