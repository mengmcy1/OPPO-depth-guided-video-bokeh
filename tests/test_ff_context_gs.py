import unittest

import numpy as np
import torch

from src.ff_context_gs import (
    bounded_components,
    combine,
    evidence_gate,
    insert,
    qualify,
    unclaimed,
    verified_front,
)
from src.ff_optical_gs import Layers
from src.ff_ordered_query import transmittance
from src.ff_signed_layers import OrderedGaussians
from src.ff_signed_observations import FEATURES


class MixedVisibility(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        torch.set_num_threads(2)

    def test_affine_reconstruction(self):
        def draw():
            color = torch.rand(4, 2, 3, 12, 19)
            a = torch.rand_like(color[:, :, :1])
            a[-1] = 1.0
            a[0, ..., :3, :3] = 1.0
            return color, a

        def compose(c, a):
            return (transmittance(a) * a * c).sum(0)

        old, aa = draw()
        new, ab = draw()
        for g in [torch.zeros_like(aa[0]), torch.ones_like(aa[0]), torch.rand_like(aa[0])]:
            col, m, share = combine(old, aa, new, ab, g)
            torch.testing.assert_close(compose(col, m), torch.lerp(compose(old, aa), compose(new, ab), g))
            self.assertTrue((share >= 0).all() and (share <= 1).all())
            self.assertTrue((m[-1] == 1).all())

    def test_no_selection(self):
        blank = torch.full((1, 4, 40, 60), -18.0)
        blank[:, :, 16:18, 18:20] = 8
        self.assertIsNone(evidence_gate(blank, (160, 240)))
        blank[:, :, 14:36, 31:36] = 8
        self.assertGreater(float(evidence_gate(blank, (160, 240)).max()), 0.95)

    def test_depth_checks_opposite_sides_of_one_component(self):
        w = np.zeros((76, 112), np.uint8)
        w[4:69, 20:28] = 255
        w[4:69, 52:60] = 255
        d = np.full(w.shape, 0.2, "f")
        d[:, 20:28] = 0.71
        d[:, 50:] = 0.72
        good = bounded_components(w, d)
        self.assertTrue(good[4:69, 20:28].all())
        self.assertFalse(good[:, 52:60].any())
        np.testing.assert_array_equal(bounded_components(w.T, d.T), good.T)

    def test_open_area_is_required(self):
        from types import SimpleNamespace

        gate = torch.zeros(1, 1, 28, 70)
        gate[..., 4:12] = 1
        gate[..., 35:47] = 1
        alpha = torch.zeros_like(gate)
        alpha[..., 4:11] = 0.95
        background = SimpleNamespace(blocker=None, alpha=alpha)
        changed = unclaimed(gate, background)
        self.assertEqual(int(changed[..., 4:12].count_nonzero()), 0)
        self.assertEqual(float(changed[..., 35:47].min()), 1.0)
        tex = torch.zeros(4, 28, 70)
        tex[3, :, 35:47] = 0.90
        background.blocker = tex, alpha[0, 0]
        self.assertIsNone(unclaimed(gate, background))

    @torch.no_grad()
    def test_reference_pin(self):
        x = torch.randint(256, (1, FEATURES, 48, 56), dtype=torch.uint8)
        pred = OrderedGaussians()(x)
        a = pred.alpha[1]
        raw = pred.central()
        self.assertIsNone(qualify(None, pred))
        d = torch.cat([torch.ones_like(a), torch.zeros_like(a)], 1)
        base = Layers(raw * a, raw, a, d, raw.new_zeros(1, 12, 48, 56), d * 0)
        mixed = insert(base, pred, torch.rand_like(a), 0.5)
        torch.testing.assert_close(mixed.central(), raw, atol=2.0e-6, rtol=0)
        self.assertTrue((mixed.disparity[:-1] >= mixed.disparity[1:]).all())

        # A nearer untracked exterior can be an invalid backing only when
        # a different foreground object is inserted at that position.
        d[:, 1] = 1.25
        gate = torch.zeros_like(a)
        gate[..., 10:16] = 0.25
        with_conflict = insert(base, pred, gate, 0.5)
        corrected = insert(base, pred, gate, 0.5, ordered=True)
        mask = (gate > 0).expand_as(corrected.disparity[:-1])
        self.assertTrue(((with_conflict.disparity[:-1] < with_conflict.disparity[1:]) & mask).any())
        self.assertFalse(((corrected.disparity[:-1] < corrected.disparity[1:]) & mask).any())
        torch.testing.assert_close(corrected.central(), raw, atol=2.0e-6, rtol=0)
        unchanged = (gate == 0).expand_as(corrected.disparity)
        torch.testing.assert_close(corrected.disparity[unchanged], with_conflict.disparity[unchanged])

    def test_component_needs_both_depth_and_front_evidence(self):
        from types import SimpleNamespace

        w = torch.zeros(1, 1, 40, 50)
        n = torch.zeros_like(w)
        m = torch.zeros_like(w)
        z = np.full((40, 50), 0.3, np.float32)
        for left in [4, 18, 32]:
            w[..., left : left + 7] = 1.0
            n[..., left : left + 7] = 0.9
        z[:, 4:11] = 0.68
        z[:, 32:39] = 0.68
        n[..., 32:39] = 0.05
        m[..., 32:39] = 0.95
        state = SimpleNamespace(alpha=(n, torch.zeros_like(n), m, torch.ones_like(m)))
        kept = verified_front(w, state, z, 0.50)
        torch.testing.assert_close(kept.sum(), torch.tensor(40.0 * 7))
        self.assertTrue((kept[..., 4:11] == 1.0).all())
        self.assertIsNone(verified_front(w, state, z, 0.8))


if __name__ == "__main__":
    unittest.main()
