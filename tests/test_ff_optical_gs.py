"""Optical geometry, interventions and gradients of the research-only GS model."""

import math
import os
import unittest

import numpy as np
import torch

from src.ff_horn_support import exit_weight, revert, thin_proximity
from src.ff_optical_gs import (
    EvidenceQuery,
    OpticalGS,
    bounded_sheet,
    display,
    flat_sheet,
    pull_views,
    push_views,
    ray_factors,
    render_one,
    with_thickness,
)


def example(device="cpu"):
    torch.manual_seed(13)
    rgb = torch.randint(256, (1, 3, 28, 36), dtype=torch.uint8, device=device)
    q = rgb[:, :1]
    distance = torch.linspace(-10, 10, 36, device=device).expand_as(q)
    return torch.cat([rgb, q, (distance * 5 + 128).byte()], 1)


class Geometry(unittest.TestCase):
    def test_directional_response(self):
        d = torch.linspace(-0.7, 2.4, 99, dtype=torch.double).reshape(9, 11)
        p = torch.tanh(torch.randn(6, *d.shape, dtype=d.dtype))
        xyz, basis = ray_factors(d, p, "ray")
        x, y, z = xyz.unbind(-1)
        w = d.shape[1]

        def jac(a, b):
            j = torch.zeros((*d.shape, 2, 3), dtype=d.dtype)
            j[..., 0, 0] = j[..., 1, 1] = w / z
            j[..., 0, 2] = (a - w * x) / z.square()
            j[..., 1, 2] = (b - w * y) / z.square()
            return j

        origin = jac(0.0, 0.0) @ basis
        torch.testing.assert_close(origin[..., 2], torch.zeros_like(origin[..., 2]))
        sx, sy = origin[..., :2].norm(dim=-2).unbind(-1)
        torch.testing.assert_close(sx, 0.35 + 0.032 * p[2])
        torch.testing.assert_close(sy, 0.35 + 0.032 * p[3])
        shift = d.new_tensor([3.1, -2.7])
        derivative = torch.stack([0.2 * p[0], 0.2 * p[1], 0.025 * (2.5 * p[5]).exp()], -1)
        torch.testing.assert_close(jac(*shift) @ basis - origin, shift[:, None] * derivative[..., None, :])
        target = 0.37
        u = (x - shift[0] / w) * w / z + w * 0.5 + shift[0] * (target + 2)
        torch.testing.assert_close(u, torch.arange(w) + 0.5 + (target - d) * shift[0])

    def test_screen_control_uses_mean_covariance(self):
        d = torch.rand(7, 5, dtype=torch.double)
        p = torch.tanh(torch.randn(6, *d.shape, dtype=d.dtype))
        r = 5.0
        xyz, v = ray_factors(d, p, "axial")
        _, _, _, _, flat = flat_sheet(d, p, r)
        flat = flat.reshape(7, 5, 3, 3)
        x, y, z = xyz.unbind(-1)

        def at(a, b):
            j = torch.zeros((*d.shape, 2, 3), dtype=d.dtype)
            j[..., 0, 0] = j[..., 1, 1] = 5 / z
            j[..., 0, 2] = (a - 5 * x) / z.square()
            j[..., 1, 2] = (b - 5 * y) / z.square()
            cov = (v @ v.transpose(-2, -1)) - flat
            return j @ cov @ j.transpose(-2, -1)

        a = r / math.sqrt(2)
        self.assertGreater(at(a, 0).abs().amax(), 1e-5)
        # The planar sheet retains a 1e-4 third axis for a non-singular 3D covariance.
        residue = -torch.eye(2, dtype=d.dtype) * (a * 1e-4) ** 2
        torch.testing.assert_close(at(a, 0) + at(0, a), residue.expand_as(at(0, 0)), atol=1e-10, rtol=0.0)

    def test_bounded_footprint_stays_in_its_pinhole_pixel(self):
        d = torch.linspace(-0.95, 4, 120, dtype=torch.float64).reshape(10, 12)
        params = torch.linspace(-1, 1, d.numel() * 6, dtype=d.dtype).reshape(6, *d.shape)
        params[0, 0] = 1
        params[1, :, 0] = -1
        params[2:4, :, ::2] = 1
        for v in [-1.0, 0.0, 1.0]:
            params[4] = v
            xyz, _, _, weights, cov = bounded_sheet(d, params)
            x, y, z = xyz.T
            j = torch.zeros(len(z), 2, 3, dtype=z.dtype)
            j[:, 0, 0] = j[:, 1, 1] = 12 / z
            j[:, 0, 2] = -12 * x / z.square()
            j[:, 1, 2] = -12 * y / z.square()
            footprint = j @ cov @ j.transpose(-1, -2) + 0.0015 * torch.eye(2)
            inv = torch.linalg.inv(footprint)
            for i, jj in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, -1)]:
                dif = params[:2].flatten(1).T * 0.2 - d.new_tensor([i, jj])
                prob = weights * torch.exp(-0.5 * torch.einsum("ni,nij,nj->n", dif, inv, dif))
                if i == jj == 0:
                    self.assertGreater(prob.min(), 1 / 255)
                else:
                    self.assertLess(prob.max(), 1 / 255)

    def test_push_and_pull_agree_on_parallel_plane(self):
        tex = torch.rand(3, 9, 11)
        d = torch.full((9, 11), 0.7, requires_grad=True)
        points = torch.tensor([[0.0, 0.0], [0.51, -0.3], [-0.2, 0.6]])
        targets = torch.tensor([1.0, 0.0, 0.5])
        expected = pull_views(tex, d, points, targets)
        actual = push_views(tex, d, points, targets, expected)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=2e-6)
        torch.testing.assert_close(actual[0], tex, rtol=0.0, atol=0.0)
        actual.square().mean().backward()
        self.assertTrue(d.grad.isfinite().all())
        self.assertGreater(d.grad.abs().sum(), 0)

    def test_mean_thickness_removes_only_location(self):
        gs = torch.tanh(torch.randn(2, 12, 8, 6))
        changed = with_thickness(gs, "average")
        p, q = [v.reshape(2, 2, 6, -1) for v in [gs, changed]]
        torch.testing.assert_close(p[:, :, :5], q[:, :, :5])
        original = (2.5 * p[:, :, 5]).exp().mean(-1, keepdim=True)
        torch.testing.assert_close((2.5 * q[:, :, 5]).exp(), original.expand_as(q[:, :, 5]))


class Protrusions(unittest.TestCase):
    def test_mask_support_excludes_short_bumps(self):
        mask = np.zeros((90, 90), dtype=bool)
        mask[30:70, 32:68] = True
        mask[47:51, 5:32] = True
        mask[28:30, 53:56] = True
        active = thin_proximity(mask, extended_only=True)
        self.assertGreater(active[45, 14], 0.9)
        self.assertLess(active[27, 54], 0.01)
        self.assertGreaterEqual(active.min(), 0.0)
        self.assertLessEqual(active.max(), 1.0)
        self.assertFalse(thin_proximity(np.zeros_like(mask), extended_only=True).any())

    def test_only_defocused_background_can_fall_back(self):
        d = torch.full((1, 1, 33, 33), -5.0)
        far = torch.full_like(d, -10.0)
        w = exit_weight(d, far)
        self.assertTrue(torch.equal(w, torch.ones_like(w)))
        for value in [
            exit_weight(-d, far),
            exit_weight(d, -far),
            exit_weight(d, 0 * far),
            exit_weight(d, far, proximity=torch.zeros_like(d)),
            exit_weight(d, far, adjacent=(d, d + 44, 2)),
        ]:
            self.assertEqual(int(value.count_nonzero()), 0)
        im = torch.rand(1, 3, 33, 33)
        torch.testing.assert_close(revert(im, 1 - im, w), 1 - im)


class Scene(unittest.TestCase):
    def test_pinhole_and_order(self):
        x = example()
        model = OpticalGS()
        torch.nn.init.normal_(model.attributes.weight)
        layer = model(x)
        self.assertTrue((layer.d[:, 0] >= layer.d[:, 1]).all())
        self.assertTrue((layer.d > -2.0).all())
        self.assertTrue((layer.fg <= layer.alpha + 1e-5).all())
        self.assertGreaterEqual(layer.fg.min(), -1.1e-5)
        torch.testing.assert_close(display(layer.pinhole()), x[:, :3] / 255.0, rtol=0.0, atol=2e-6)
        settings = torch.tensor([[0.25, 0.0], [1.0, 3.0], [0.0, 3.0]])
        views = render_one(layer, settings, torch.tensor([[0.2, 0.5], [-0.2, -0.5]]), "push", 1)
        torch.testing.assert_close(views[0], layer.pinhole()[0])
        self.assertFalse(torch.equal(views[1], views[2]))

    def test_reader_cannot_learn_a_single_frame_shortcut(self):
        reader = EvidenceQuery()
        torch.nn.init.normal_(reader.fuse[-1].weight)
        rgb = torch.rand(2, 3, 11, 13)
        disp = torch.rand_like(rgb[:, :1])
        f = torch.randn(2, 24, 11, 13)
        bank = torch.cat([rgb, disp, torch.rand_like(disp)], 1).repeat(1, 4, 1, 1)
        delta, use = reader(f, rgb, disp, bank)
        self.assertEqual(float(delta.detach().abs().max()), 0.0)
        self.assertTrue(((use >= 0) & (use <= 1)).all())
        bank[:, 0] = 1 - bank[:, 0]
        active, _ = reader(f, rgb, disp, bank)
        self.assertGreater(float(active.detach().abs().max()), 0.0001)
        extra, _ = reader(f, rgb, disp, bank.repeat(1, 2, 1, 1))
        self.assertEqual(extra.shape, delta.shape)
        bank[:, 4::5] = 0
        delta, use = reader(f, rgb, disp, bank)
        self.assertEqual(float(delta.detach().abs().max()), 0.0)
        self.assertEqual(int(use.count_nonzero()), 0)

    @unittest.skipUnless(os.environ.get("OPPO_TEST_GS_CUDA") == "1", "Explicit GPU opt-in")
    def test_query_projects_real_opacity(self):
        x = example("cuda")
        net = OpticalGS("emit").cuda()
        bank = x.repeat(1, 4, 1, 1)
        bank[:, 4::5] = 255
        no_motion = torch.cat([x, bank], 1)
        inactive = net(no_motion)
        base = net(no_motion, evidence="none")
        self.assertEqual(int(inactive.use.count_nonzero()), 0)
        torch.testing.assert_close(inactive.fg, base.fg, rtol=0, atol=0)
        bank = bank.roll(3, -1)
        layer = net(torch.cat([x, bank], 1))
        self.assertGreater(layer.hidden.center[:, 3].max(), 0)
        self.assertTrue((layer.hidden.depth <= layer.d[:, :1]).all())
        self.assertTrue((layer.hidden.depth >= layer.d[:, 1:]).all())
        self.assertLess(float(torch.maximum(layer.fg - layer.alpha, -layer.fg).detach().max()), 1.2e-5)
        disk = layer.d.new_tensor([[0.65, 0.58], [-0.24, -0.51]])
        settings = disk.new_tensor([[1.0, 0.0], [1.0, 5.0], [0.0, 4.0]])
        results = {}
        for op in ["adaptive", "collapse", "hidden_push", "hidden_pull", "coplane", "thin_middle"]:
            results[op] = render_one(layer, settings, disk, op)
            self.assertTrue(torch.equal((255 * display(results[op][0])).round().byte(), x[0, :3]))
        self.assertGreater((results["adaptive"] - results["collapse"]).abs().detach().max(), 1.0e-5)
        gradients = torch.autograd.grad(
            results["adaptive"][1:].square().mean(),
            [layer.hidden.depth, layer.hidden.sheet[3], layer.hidden.rgb],
        )
        for item in gradients:
            self.assertTrue(item.isfinite().all())
            self.assertGreater(item.abs().sum(), 0)

    @unittest.skipUnless(os.environ.get("OPPO_TEST_GS_CUDA") == "1", "Explicit GPU opt-in")
    def test_actual_gsplat_zero_and_gradient(self):
        x = example("cuda")
        net = OpticalGS().cuda()
        torch.nn.init.normal_(net.attributes.weight, std=0.04)
        scene = net(x)
        disk = torch.tensor([[0.5, 0.75], [-0.6, 0.2]], device="cuda")
        settings = disk.new_tensor([[1.0, 0.0], [1.0, 3.0], [0.0, 4.0]])
        for method in ("ray", "flat", "fixed", "axial", "adaptive"):
            render = render_one(scene, settings, disk, method=method)
            self.assertTrue(render.isfinite().all())
            zero = (255 * display(render[0])).round().byte()
            self.assertTrue(torch.equal(zero, x[0, :3]))
        render = render_one(scene, settings, disk, method="ray")
        d, g, a = torch.autograd.grad(render[1:].square().mean(), [scene.d, scene.gs, scene.alpha])
        for v in [d, g[:, 5::6], g[:, 0::6], a]:
            self.assertTrue(v.isfinite().all())
            self.assertGreater(v.abs().sum(), 0)


if __name__ == "__main__":
    unittest.main()
