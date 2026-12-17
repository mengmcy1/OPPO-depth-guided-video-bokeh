"""Connected edits, mixed radiance and finite shutter sampling."""

import unittest

import numpy as np
import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_edge_step import (
    StepFilter,
    compact_proposals,
    integrate_boundary,
    isolated,
    proposals,
)
from src.ff_plate_optics import joint_lens


class StepDecisions(unittest.TestCase):
    def test_connected_diagonals_support_and_border(self):
        foreground = np.zeros((21, 24), bool)
        foreground[2:4, 3] = True
        foreground[0, 5] = True
        foreground[4, 11] = True
        foreground[5, 12] = True
        foreground[6, 13] = True
        foreground[15, 4:6] = True
        eligible = foreground.copy()
        eligible[15, 5] = False
        expected = np.zeros_like(eligible)
        expected[2:4, 3] = True
        np.testing.assert_array_equal(isolated(foreground, eligible), expected)
        with self.assertRaises(ValueError):
            isolated(foreground, eligible[1:])

    def test_proposals_have_bounded_area(self):
        mask = np.zeros((28, 42), bool)
        mask[1:8, 3:10] = True
        mask[12:17, 11:21] = True
        mask[8:11, -2:] = True
        drop = compact_proposals(mask)
        self.assertEqual(int(drop.sum()), 49)
        self.assertTrue(drop[1:8, 3:10].all())
        self.assertFalse(compact_proposals(np.zeros_like(mask)).any())

    def test_new_island_is_removed_only_after_the_spur_is_cut(self):
        p = torch.zeros(16, 21)
        a = p.clone()
        a[8, 7:10] = 0.72
        p[8, 7] = 0.28  # weak endpoint attached to the two strict proposals
        a[10, 3] = 0.7
        p[10, 3] = 0.82
        edited = torch.ones_like(a, dtype=torch.bool)
        edited[8, 16] = False
        a[8, 16] = 1
        nf = torch.ones_like(a) * 0.5
        ff = -torch.ones_like(a) * 8
        args = a, p, edited, nf, ff, ff + p * (nf - ff)
        first = proposals(*args, mode="supported")
        second = proposals(*args)
        self.assertFalse(first[8, 7])
        self.assertTrue(first[8, 8:10].all())
        self.assertTrue(second[8, 7:10].all())
        self.assertEqual(int(second.sum()), 3)
        self.assertEqual(float(a[8, 16]), 1)

    def test_large_coherent_correction_kept(self):
        p = torch.zeros(98, 42)
        p[:, :12] = 1
        a = p.clone()
        a[3:-3, 12:14] = 0.86
        edited = torch.ones_like(a, dtype=torch.bool)
        near = torch.zeros_like(p)
        far = near - 8
        drop = proposals(a, p, edited, near, far, -8 * (1 - p))
        self.assertFalse(drop.any())

    def test_budget_only_crosses_unreliable_step(self):
        rng = torch.Generator().manual_seed(912)
        img = torch.rand(24, 48, 3, generator=rng, dtype=torch.float64)
        fg = torch.zeros(*img.shape[:2], dtype=torch.bool)
        fg[:, :24] = True
        weight = torch.rand(24, 48, generator=rng, dtype=img.dtype)
        actual = integrate_boundary(img, fg, weight)
        torch.testing.assert_close(actual[:, :23], img[:, :23], rtol=0, atol=0)
        torch.testing.assert_close(actual[:, 25:], img[:, 25:], rtol=0, atol=0)
        torch.testing.assert_close(actual.sum((0, 1)), img.sum((0, 1)), rtol=0, atol=1.0e-10)
        self.assertTrue((actual >= 0).all() and (actual <= 1).all())
        torch.testing.assert_close(integrate_boundary(img, fg, weight * 0), img, rtol=0, atol=0)

    def test_empty_steps_and_unchanged_tracking(self):
        kernel = StepFilter()
        src = torch.rand(28, 18, 3)
        self.assertIs(kernel.composite(src, src), src)
        q = torch.rand(28, 18)
        mask = torch.zeros_like(q, dtype=torch.bool)
        returned = kernel(alpha=q, prior=q, edited=mask, nr=q, fr=q - 10, coc=q, rgb=src, fcol=src)
        torch.testing.assert_close(returned, q, rtol=0, atol=0)
        torch.testing.assert_close(kernel.composite(src, 1 - src), src, rtol=0, atol=0)


class PlateFootprint(unittest.TestCase):
    @staticmethod
    def layers(image, dist):
        return torch.zeros_like(dist), srgb_to_linear(image), torch.zeros_like(image)

    def test_no_matte_or_color_change_at_closed_pupil(self):
        x = torch.rand(1, 3, 24, 40)
        d = torch.zeros_like(x[:, :1]) - 5
        f = x.flip(3)
        for v in joint_lens(self.layers, x, d, 2 * d, f, samples=1, filter_plate=True):
            self.assertIs(v, f)

    def test_constant_radiance_is_invariant(self):
        image = torch.full((1, 3, 18, 34), 0.53)
        d = torch.full_like(image[:, :1], -6)
        for v in joint_lens(self.layers, image, d, 2 * d, image, samples=32, scheme="split", filter_plate=True):
            torch.testing.assert_close(v, image, atol=2.0e-6, rtol=0)

    def test_filter_reduces_aliasing_on_far_texture(self):
        # Same plane, same field of view, same number of pupil nodes.
        # A larger pupil sum is solely a numerical quadrature reference.
        image = torch.rand(1, 3, 46, 52, generator=torch.Generator().manual_seed(1))
        d = torch.full_like(image[:, :1], -5)

        def view(samples, filtered):
            return joint_lens(
                self.layers, image, d, 2 * d, image, samples=samples, scheme="split", filter_plate=filtered
            )[0][:, :, 12:-12, 12:-12]

        ref = view(192, False)
        self.assertLess((ref - view(32, True)).abs().mean(), (ref - view(32, False)).abs().mean())


if __name__ == "__main__":
    unittest.main()
