"""Optical contracts for the experimental surface-grouped renderer."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from src.ff_aperture_axes import ApertureAxes, context, reproject
from src.ff_aperture_motion import Patch, targeted
from src.ff_aperture_visibility import (
    exclusive_product,
    intersections,
    projection,
    reduce_hits,
    saturate,
    tents,
)
from src.ff_hidden_transport import (
    backward_inputs,
    carry,
    fill_from_history,
    hidden_rgb,
    translate,
)
from src.ff_sparse_pupil import assemble, compose, condition, directions
from src.ff_step_inference import load_patch, store_patch
from src.ff_surface_slots import compose_slots


def example(device):
    h, w = 28, 40
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    alpha = (xx < 18).float() + 0.4 * (xx == 18)
    high, low = torch.ones_like(alpha), torch.zeros_like(alpha)
    fg = torch.stack([high * 0.75, low, low])
    bg = torch.stack([low, low, high * 0.5])
    raw = alpha * fg + (1.0 - alpha) * bg
    pts = raw.new_tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    return assemble(high, low, alpha, raw, bg, alpha, 6.0, directions(pts)), bg, pts


class Compositing(unittest.TestCase):
    def test_coverage_does_not_use_density_as_opacity(self):
        rays = torch.tensor([0, 0, 1, 1, 1])
        ids = torch.arange(5)
        mass = torch.full((5,), 0.09)
        z = torch.tensor([1.0, 0.1, 1.0, 1.0, 0.0])
        rgb = torch.tensor(
            [[1, 0, 0, 1], [0, 0, 1, 1], [0.5, 0, 0, 0.5], [0, 0.5, 0, 0.5], [0, 0, 1, 1.0]],
            dtype=torch.float32,
        )
        default = torch.zeros((1, 1, 2, 3))
        r = reduce_hits((rays, ids, mass), z, rgb, default, within="linear")
        torch.testing.assert_close(r.view(2, 3), torch.tensor([[1.0, 0, 0], [0.25, 0.25, 0.5]]))
        normalized = reduce_hits((rays, ids, mass), z, rgb, default, separation=20.0)
        self.assertAlmostEqual(float(normalized[0, 0, 0, 0]), 1 / (2 - 0.09), places=6)

    def test_mass_saturation_differs_from_two_partial_occluders(self):
        h = torch.zeros((1, 1, 1, 3))
        hits = (torch.tensor([0, 0, 0]), torch.arange(3), torch.ones(3))
        rgba = torch.tensor([[0.5, 0, 0, 0.5], [0, 0.5, 0, 0.5], [0, 0, 1, 1.0]])
        z = torch.tensor([1.0, 0.99, 0.0])
        capped = saturate(hits, rgba, h)
        torch.testing.assert_close(capped.flatten(), torch.tensor([0.5, 0.5, 0.0]))
        c = SimpleNamespace(rgba=rgba, disparity=z)
        ordered = compose_slots(hits, c, torch.tensor([1, 0, 2]), h, 3)
        torch.testing.assert_close(ordered.flatten(), torch.tensor([0.5, 0.25, 0.25]))
        self.assertFalse(torch.allclose(reduce_hits(hits, z, rgba, h), ordered))

    def test_empty_and_product(self):
        a = torch.tensor([0.2, 0.5, 0.3, 1.0, 0.5])
        t = exclusive_product(a, torch.tensor([True, False, False, True, False]))
        torch.testing.assert_close(t, torch.tensor([1.0, 0.8, 0.4, 1.0, 0.0]), atol=2.0e-7, rtol=0.0)
        black = torch.ones(1, 1, 1, 3)
        empty = torch.empty(0, dtype=torch.long)
        self.assertTrue(reduce_hits((empty, empty, empty.float()), a, torch.zeros(5, 4), black).equal(black))

    def test_opening_and_tent_center(self):
        bank, plate, pts = example("cpu")
        self.assertTrue(bank.second[9, 16])
        self.assertFalse(bank.second[9, 2])
        self.assertEqual(len(bank.cloud.ids), bank.alpha.numel() + bank.allocated)
        for sigma in (None, 0.35):
            h = tents(bank.cloud, pts[:1] * 0.0, 0.3, sigma=sigma)
            bg = bank.raw.permute(1, 2, 0)[None]
            result = reduce_hits(h, bank.cloud.disparity, bank.cloud.rgba, bg)
            torch.testing.assert_close(bg, result, rtol=0.0, atol=2.0e-6)
        with self.assertRaises(ValueError):
            compose(bank, {"bg": plate}, pts, 6.1, 0.1)

    def test_slot_reduction_and_slice(self):
        bank, _, pts = example("cpu")
        ids = torch.arange(len(bank.cloud.ids))
        norm = torch.ones(len(ids), 2)
        # A slice never changes the center or a fully opaque observation.
        out = condition(bank.cloud.rgba, ids, ids * 0, pts[:1] * 0, norm, 6.0, torch.tensor([2.0, 2.0]))
        torch.testing.assert_close(out, torch.ones_like(out))

    def test_translations_and_ttl(self):
        near, far = torch.tensor([1.0, 3.0]), torch.tensor([4.0, 2.0])
        a, b = translate(near, far, 1.0, 0.25)
        torch.testing.assert_close(b, near)
        torch.testing.assert_close(b + 0.75 * a, far)
        ramp = torch.arange(6).float().view(1, 1, 6).expand(3, 4, 6)
        height = torch.zeros(4, 6)
        clean = height == 0
        dark = ~clean
        state = carry(None, ramp, height, clean, dark, a * 0)
        for step in range(3):
            state = carry(state, ramp * 0.0, height, dark, clean, a * 0, ttl=2)
            image, weight = fill_from_history(state, ramp * 0.0, height + 1.0)
            self.assertTrue(bool(weight.any()) == (step < 2))
            self.assertLessEqual(float(image.max()), float(ramp.max()))
        state = carry(None, ramp, height, clean, dark, a * 0)
        invalid = carry(state, ramp, height + 0.2, dark, clean, a * 0)
        self.assertFalse(bool(invalid.confidence.any()))

    def test_reconstruct_selected_points_from_companion(self):
        bank, plate, _ = example("cpu")
        field = Patch((slice(10, 38), slice(4, 44)), bank, plate, bank.alpha, 0.2)
        with tempfile.TemporaryDirectory() as tmp:
            key = Path(tmp) / "step.npz"
            store_patch(key, field)
            with self.assertRaises(FileExistsError):
                store_patch(key, field)
            loaded = load_patch(key, "cpu")
            self.assertEqual(loaded.roi, field.roi)
            self.assertEqual(loaded.bank.maximum, bank.maximum)
            for k in ("centers", "covars", "density", "rgba", "disparity", "ids", "extra"):
                self.assertTrue(torch.equal(getattr(bank.cloud, k), getattr(loaded.bank.cloud, k)))


@unittest.skipUnless(os.environ.get("OPPO_TEST_GS_CUDA") == "1", "Explicit GPU opt-in")
class CUDACompositing(unittest.TestCase):
    def test_cull_preserves_all_covered_pixels(self):
        bank, plate, disk = example("cuda")
        active = torch.zeros_like(bank.alpha)
        active[4:17, 17:21] = 1.0
        active[7, 32] = 0.2
        part = Patch((slice(0, 28), slice(0, 40)), bank, plate, active, 0.0)
        for radius, focus in ((0.0, 1.0), (6.0, 0.15), (3.4, 0.7)):
            reference = part.paint(disk, radius, focus)
            fast = targeted(part, disk, radius, focus)
            torch.testing.assert_close(fast[active > 0], reference[active > 0], atol=1.0e-6, rtol=0)

    def test_order_anchor_gradient(self):
        bank, bg, disk = example("cuda")
        unit = torch.zeros_like(disk[:1])
        _, _, meta = projection(bank.cloud, disk * 3, 0.43)
        r, g, _ = intersections(bank.cloud, meta)
        d = bank.cloud.disparity[g]
        self.assertTrue((r[1:] >= r[:-1]).all())
        self.assertTrue(((r[1:] != r[:-1]) | (d[1:] <= d[:-1])).all())
        head = ApertureAxes().cuda()
        act = head(context(bank, bg))
        deep = reproject(bank, act, volume=True)
        center = compose(deep, {"orig": bg}, unit, 0.0, 0.15, compare=False)["orig"]
        torch.testing.assert_close(center, bank.raw.permute(1, 2, 0), rtol=0.0, atol=1.0e-6)
        output = compose(deep, {"orig": bg}, disk, 5.5, 0.39, compare=False)["orig"]
        output.square().mean().backward()
        self.assertTrue(all(torch.isfinite(t.grad).all() for t in head.parameters()))
        self.assertGreater(float(head.net[-1].weight.grad.abs().sum()), 0.0)

    def test_donor_updates_hidden_only(self):
        bank, bg, disk = example("cuda")
        before = bank.raw.permute(1, 2, 0)
        target = bg.permute(1, 2, 0)[None].clone()
        target[..., 1] = 0.3
        keep = bank.alpha.new_ones(1, *bank.alpha.shape)
        data, mass, report = backward_inputs(bank, disk[:1] * 5, disk[:1] * 0, target, keep)
        self.assertGreater(report["valid"], 0)
        self.assertLess(report["updated"], report["initial"])
        plate = hidden_rgb(bank, bg, data, mass)
        self.assertTrue(torch.equal(plate[:, bank.alpha < 1], bg[:, bank.alpha < 1]))
        pin = compose(bank, {"posterior": plate}, disk[:1], 0.0, 0.5, compare=False)["posterior"]
        torch.testing.assert_close(pin, before, rtol=0.0, atol=1.0e-6)


if __name__ == "__main__":
    unittest.main()
