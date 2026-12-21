"""Core optics and temporal evidence invariants for the feed-forward experiments."""

import math
import os
import unittest

import numpy as np
import torch

from src.ff_exposure_query import ExposureQuery
from src.ff_optical_gs import OpticalGS, bounded_sheet, display
from src.ff_ordered_query import (
    LayerQuery,
    preserve_hidden,
    render_stack,
    sensor_exact,
    transmittance,
    warp,
    witnesses,
)
from src.ff_ordered_video import background_centres, stratify
from src.ff_query_observations import coords, disparity_fit, view
from src.ff_query_surfaces import (
    ValueConfidence,
    Witness,
    aperture_fields,
    directional_sheet,
    disk_average_sheet,
    protect_backing,
    render,
)
from src.ff_video_priors import focus_curve, fuse, motion_seed, revisit


def sensor(device="cpu"):
    torch.manual_seed(90)
    x = torch.randint(255, (1, 5, 24, 36), device=device, dtype=torch.uint8)
    x[:, 4] = torch.linspace(0, 255, 36, device=device, dtype=torch.uint8)
    bank = torch.randint(1, 256, (1, 4, 10, 24, 36), dtype=torch.uint8, device=device)
    return x, bank


def planes(device="cpu"):
    torch.manual_seed(9)
    rgb = torch.rand(3, 24, 36, device=device)
    q = torch.zeros(24, 36, dtype=torch.long, device=device)
    q[:, 12:] = 1
    q[12:, 20:] = 2
    d = rgb.new_tensor([0.90, 0.62, 0.04])
    motion = rgb.new_tensor([[[0.0, 0.0, 1.0]] * 3, [[0.5, 0.5, 0.8]] * 3])
    seen = witnesses(torch.stack([rgb.roll(5, -1), rgb]), torch.stack([q.roll(5, -1), q]), motion)
    return rgb, q, d, seen


class Observations(unittest.TestCase):
    def test_reciprocal_flow_is_evaluated_only_once(self):
        from unittest.mock import patch

        from src import ff_query_flow as source

        for n in [5, 11, 25, 60]:
            rgb = np.arange(n)
            pairs = []

            def fake(_net, _trans, ref, targets, pairs=1, record=pairs):
                self.assertEqual(pairs, 1)
                record.extend((min(ref, x), max(ref, x)) for x in targets)
                # Deliberately asymmetric in the direction.
                return torch.tensor([[[ref, x], [x, ref]] for x in targets])

            with patch.object(source, "raw_flow", fake):
                visited = list(source.bidirectional_pairs(rgb, None, None))
            self.assertEqual(len(visited), n)
            self.assertEqual(len(set(pairs)), len(pairs))
            if n == 25:
                self.assertEqual(len(pairs), 60)
            for j, ids, flows in visited:
                self.assertEqual(ids, source.source_indices(j, n))
                np.testing.assert_array_equal(np.stack(flows), np.asarray([[[j, k], [k, j]] for k in ids]))

    def test_conservative_temporal_support(self):
        from src.ff_exposure_query import adjustment, limit_update, motion_consensus

        x, bank = sensor()
        layer = OpticalGS()(x)
        head = ExposureQuery()
        result, _ = head(layer, x, bank)
        dx = adjustment(layer, result)
        y, z = torch.meshgrid(torch.arange(24), torch.arange(36), indexing="ij")
        grid = torch.stack([2 * (z + 0.5) / 36 - 1, 2 * (y + 0.5) / 24 - 1], dim=-1)[None]
        one = torch.ones_like(dx[:, :1])
        stable = motion_consensus(dx, [(dx, grid, one)])
        self.assertGreater(float(stable.min()), 0.9999)
        ignored = motion_consensus(dx, [(-dx, grid, one * 0)])
        torch.testing.assert_close(ignored, one, atol=0.0, rtol=0.0)
        signal = dx.new_ones(dx.shape)
        opposite = motion_consensus(signal, [(-signal, grid, one), (-signal, grid, one)])
        torch.testing.assert_close(opposite, one * 0.2)
        for k in [0.0, 0.2, 0.5, 1.0]:
            modified = limit_update(layer, result, one * k)
            torch.testing.assert_close(layer.pinhole(), modified.pinhole(), atol=2.0e-6, rtol=0.0)
            self.assertTrue((modified.alpha >= 0).all() and (modified.alpha <= 1).all())

    def test_local_gs(self):
        import tempfile
        from pathlib import Path

        from src.ff_gs_scene import LocalGS

        x, _ = sensor()
        y = LocalGS.encode(OpticalGS()(x))
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "snapshot.npz"
            y.store(file)
            z = LocalGS.load(file, "cpu")
            with self.assertRaises(FileExistsError):
                y.store(file)
        for a, b in [(z.front, y.front), (z.rear, y.rear)]:
            for field in vars(a):
                torch.testing.assert_close(getattr(a, field), getattr(b, field), rtol=0, atol=0)

    def test_offset_gate_zero(self):
        from dataclasses import replace

        x, _bank = sensor()
        base = OpticalGS()(x)
        scene = replace(base, gs=torch.rand_like(base.gs) * 2 - 1)
        disk = torch.tensor([[0.3, -0.3]])
        center = render(scene, torch.zeros(1, 2), disk, base_mode="push_gated")
        torch.testing.assert_close((display(center) * 255).round(), x[:, :3].float(), atol=0, rtol=0)
        shifted = render(scene, torch.zeros(1, 2), disk, base_mode="push_param")
        self.assertGreater(float((shifted - center).abs().max()), 1.0e-3)

    @unittest.skipUnless(os.environ.get("OPPO_TEST_GS_CUDA") == "1", "Explicit GPU opt-in")
    def test_video_scene_replay(self):
        import tempfile
        from dataclasses import replace
        from pathlib import Path

        from src.ff_gs_scene import LocalGS
        from src.ff_pupil import prefilter

        x, _ = sensor("cuda")
        layer = OpticalGS().cuda()(x)
        disk = layer.d.new_tensor([[0.4, 0.12], [-0.4, -0.12], [0.33, -0.6], [-0.33, 0.6]])
        r = 4.8
        focus = 0.5
        d = torch.ones_like(layer.d[0, 1]) * 1.15
        mask = torch.rand_like(d)
        top = torch.cat([layer.bg[0] * mask[None], mask[None]], 0)
        cmd = layer.d.new_tensor([[focus, r]])

        def filtered(tex, depth):
            return prefilter(tex.permute(1, 2, 0), r * (depth + 0.5 - 1), len(disk), 1.35).permute(2, 0, 1)

        exposed = filtered(torch.cat([layer.fg, layer.alpha], 1)[0], layer.d[0, 0])[None]
        far = filtered(layer.bg[0], layer.d[0, 1])[None]
        for blocked, adaptive in ((False, False), (True, False), (True, True)):
            axes = torch.rand_like(layer.gs[0, :6]) * 2 - 1 if adaptive else None
            scene = replace(layer, blocker=(top, d) if blocked else None, blocker_axes=axes)
            filtered_scene = replace(
                scene,
                fg=exposed[:, :3],
                alpha=exposed[:, 3:],
                bg=far,
                blocker=(filtered(top, d), d) if blocked else None,
            )
            reference = render(filtered_scene, cmd, disk, base_mode="adaptive")[0]
            with tempfile.TemporaryDirectory() as directory:
                file = Path(directory) / "unit.npz"
                LocalGS.encode(scene, filtered=True).store(file)
                packed = LocalGS.load(file)
            self.assertEqual(packed.blocker is not None, blocked)
            with self.assertRaises(ValueError):
                packed.render(disk * r, focus)
            measured = packed.render(disk * r, focus, radius=r)
            stack = packed.render(disk * r, focus, radius=r, per_ray=True)
            torch.testing.assert_close(stack.mean(0), measured)
            torch.testing.assert_close(measured, reference, atol=3.0e-6, rtol=0)

    def test_offaxis_covariance(self):
        torch.manual_seed(714)
        d = torch.rand(10, 14)
        params = torch.rand(6, 10, 14) * 2 - 1
        k = torch.randn(2, 10, 14)
        xyz, _, _, _, sigma = directional_sheet(d, params, k)
        opposite = directional_sheet(d, params, -k)[-1]
        base = bounded_sheet(d, params)[-1]
        torch.testing.assert_close((sigma + opposite) / 2, base, rtol=1.0e-5, atol=1.0e-8)
        self.assertGreater(float(torch.linalg.eigvalsh(sigma).min()), 0.0)
        torch.testing.assert_close(sigma[:, 2, 2], base[:, 2, 2])

        # The two off-axis footprints have different widths even when
        # centre positions and total depth variance stay the same.
        def project(x):
            jac = torch.zeros(len(xyz), 2, 3)
            jac[:, :2, :2] = torch.eye(2)
            jac[:, :, 2] = -(xyz[:, :2] - x) / xyz[:, 2:]
            jac *= (14 / xyz[:, 2:])[:, :, None]
            return jac @ (sigma - base) @ jac.transpose(1, 2)

        u = torch.tensor([0.20, 0.03])
        self.assertGreater(float(project(u).abs().max()), 1.0e-4)
        torch.testing.assert_close(project(u), -project(-u), rtol=1.0e-4, atol=1.0e-5)
        torch.testing.assert_close(project(0), torch.zeros(len(xyz), 2, 2), rtol=0.0, atol=1.0e-5)

    def test_subject_graph(self):
        from src.ff_semantic_seed import partitions, rank

        rng = np.random.default_rng(5)
        x = rng.normal(size=(10, 14, 6)) * 0.04
        x[2:6, 1:5, 0] += 1
        att = np.ones((10, 14), np.float32)
        att[2:6, 1:5] = 5
        a = partitions(x.reshape(-1, 6), att)
        px, py = rank(a, (100, 140))
        self.assertTrue(10 <= px < 50 and 20 <= py < 60)
        self.assertEqual(rank(a, (100, 140), np.full((100, 140), 127, "uint8")), [px, py])

    @unittest.skipUnless(os.environ.get("OPPO_TEST_GS_CUDA") == "1", "Explicit GPU opt-in")
    def test_pupil_slopes(self):
        x, bank = sensor("cuda")
        encoder = OpticalGS().cuda()
        model = Witness(update=True).cuda()
        y = model(encoder(x), x, bank)
        y.slopes = torch.randn_like(y.slopes).requires_grad_(True)
        opt = {"obs_mode": "merged", "base_mode": "slanted"}
        disk = y.slopes.new_tensor([[0.7, 0.1], [-0.7, -0.1]])
        cmd = y.slopes.new_tensor([[0.0, 0.0], [1.0, 5.0]])
        im, weights = render(y, cmd, disk, rays=True, **opt)
        values = aperture_fields(y, cmd, disk, base_mode="slanted")
        torch.testing.assert_close(weights, values[:, :, 1:], rtol=2.0e-5, atol=1.0e-6)
        torch.testing.assert_close((display(im[:1]) * 255).round(), x[:, :3].float(), rtol=0.0, atol=0.0)
        im[1].square().mean().backward()
        self.assertTrue(torch.isfinite(y.slopes.grad).all())
        self.assertGreater(float(y.slopes.grad.abs().max()), 0.0)

    def test_plane_occupancy_is_not_visibility(self):
        x, q, d, bank = planes()
        # The second source is behind layer zero here. It tells the network
        # there is no object at that depth without giving it any colour.
        self.assertEqual(bank[0, 1, 3, 4, 15].item(), 0.0)
        self.assertEqual(bank[0, 1, 4, 4, 15].item(), 1.0)
        # A farther layer hidden by the source gets neither colour nor free-space evidence.
        self.assertEqual(bank[2, 1, :5, 4, 4].abs().max().item(), 0.0)
        y = LayerQuery()(x, q, d, bank)
        self.assertTrue(torch.all(y.d[1:] <= y.d[:-1]))
        self.assertTrue(torch.all(y.alpha[-1] == 1))
        self.assertTrue(torch.all((y.alpha <= 1.0) & (y.alpha >= 0.0)))

    def test_central_projection_and_fallback(self):
        x, q, d, bank = planes()
        net = LayerQuery()
        with torch.no_grad():
            torch.nn.init.normal_(net.decode[-1].weight, 0, 0.07)
        for mode in ["none", "full", "uniform", "no_presence", "no_color"]:
            y = net(x, q, d, bank, mode=mode)
            image = (y.colors * y.alpha * transmittance(y.alpha)).sum(0)
            torch.testing.assert_close(image, x, atol=1e-6, rtol=0)
            if mode == "none":
                z = net(x, q, d, bank.flip(1), mode=mode)
                torch.testing.assert_close(y.colors, z.colors)
            if mode == "full":
                z = net(x, q, d, bank.flip(1))
                torch.testing.assert_close(y.colors, z.colors, rtol=1.0e-5, atol=1.0e-6)
        target = torch.randint(2, (1, 3, 12, 18)).float()
        alpha = torch.rand(4, 1, 12, 18)
        alpha[-1] = 1
        corrected = sensor_exact(target, torch.rand(4, 3, 12, 18), alpha, torch.zeros_like(alpha))
        torch.testing.assert_close(
            (corrected * alpha * transmittance(alpha)).sum(0, keepdim=True), target, atol=2e-6, rtol=0
        )

    def test_hidden_colours_survive_black_or_white_foreground(self):
        torch.manual_seed(7)
        a = torch.rand(5, 1, 11, 17)
        a[-1] = 1.0
        color = torch.rand(5, 3, 11, 17)
        sensor_rgb = torch.randint(3, (1, 3, 11, 17)).float() / 2
        surface = torch.randint(5, (1, 1, 11, 17))
        rank = torch.arange(5)[:, None, None, None]
        same = (rank == surface).float()
        z, new = preserve_hidden(sensor_rgb, color, a, same)
        below = (rank > surface).expand_as(z)
        torch.testing.assert_close(z[below], color[below], rtol=0, atol=0)
        self.assertTrue((new >= a).all() and (new <= 1.0).all())
        torch.testing.assert_close(new[same == 0], a[same == 0])
        torch.testing.assert_close(
            (z * new * transmittance(new)).sum(0, keepdim=True), sensor_rgb, atol=2e-6, rtol=0.0
        )
        dark = torch.zeros((1, 3, 1, 1))
        im = torch.cat([dark, dark + 1.0])
        alpha = torch.tensor([0.98, 1.0]).reshape(2, 1, 1, 1)
        s = torch.tensor([1.0, 0.0]).reshape_as(alpha)
        solved, p = preserve_hidden(dark, im, alpha, s)
        self.assertEqual(float(p[0]), 1.0)
        self.assertEqual(float(solved[1].min()), 1.0)
        self.assertEqual(float(sensor_exact(dark, im, alpha, s)[1].max()), 0.0)

    def test_pose_free_sampling(self):
        img = torch.arange(63).view(1, 1, 7, 9).float()
        shift = img.new_tensor([[1, -1]])
        pred = warp(img, shift, shape=(2, 3), origin=(2, 2))
        torch.testing.assert_close(pred, img[:, :, 1:3, 3:6])
        rng = np.random.default_rng(420)
        pixels = rng.integers(256, size=(48, 74, 3), dtype=np.uint8)
        q = rng.random((48, 74), dtype=np.float32)
        mask = q > 0.7
        static = np.zeros((2, *q.shape, 2), "f")
        obs = view(pixels, q, mask, pixels, q, static, donor_mask=mask)
        np.testing.assert_array_equal(obs[:, :, :, :3], np.repeat(pixels[:, :, None], 3, 2))
        self.assertTrue((obs[:, :, 0, 5] > 0).all())
        self.assertTrue((obs[mask, 1:, 5] == 0).all())
        zero, slope = disparity_fit(static[0], coords(q.shape), q, np.zeros_like(q))
        self.assertFalse(np.any(zero))
        self.assertFalse(np.any(slope))

    def test_instrumented_motion_and_invariant_global_plane(self):
        rng = np.random.default_rng(655)
        h, w = 96, 144
        q = np.zeros((h, w), "f")
        fg = np.zeros((h, w), bool)
        fg[30:66, 48:96] = True
        q[fg] = 0.9
        pixels = rng.integers(256, size=(h, w, 3), dtype=np.uint8)
        other = np.roll(pixels, (2, -4), axis=(0, 1))
        flow = np.broadcast_to(np.array([-4, 2], "f"), (h, w, 2)).copy()
        shift = flow.copy()
        flow[fg] = [5, 4]
        motion = np.stack([flow, -shift])
        args = (pixels, q, fg, other, q, motion)
        raw = view(*args)
        observed, xy = view(*args, return_positions=True)
        np.testing.assert_array_equal(observed, raw)
        np.testing.assert_allclose(xy[:, :, 0], coords(q.shape) + flow)
        planes, address = view(*args, return_positions=True, plane=True)
        np.testing.assert_array_equal(planes[:, :, :2], raw[:, :, :2])
        np.testing.assert_allclose(address[:, :, 2], coords(q.shape) + shift, atol=1.0e-4)
        np.testing.assert_array_equal(planes[fg, 2, :3], pixels[fg])
        from src.ff_query_observations import background_plane

        uv = coords(q.shape)
        fallback = background_plane(uv, q, fg, flow, np.zeros_like(q), flow)
        self.assertIs(fallback, flow)

    def test_backing_slots_are_byte_identical(self):
        rng = np.random.default_rng(14)
        for h, w in [(43, 65), (148, 210)]:
            q, u = rng.random((2, h, w), dtype=np.float32)
            x, y = rng.integers(256, size=(2, h, w, 3), dtype=np.uint8)
            f = (rng.standard_normal((2, h, w, 2)) * 5).astype("f")
            args = (x, q, q > 0.4, y, u, f)
            for m in (None, u > 0.85):
                all_v, addresses = view(*args, donor_mask=m, return_positions=True)
                packed, positions = view(*args, donor_mask=m, return_positions=True, backing_only=True)
                np.testing.assert_array_equal(all_v[:, :, 1:], packed)
                np.testing.assert_array_equal(addresses[:, :, 1:], positions)

    def test_external_prior_and_first_frame(self):
        v = np.tile(np.arange(18, dtype="uint8") * 5, (5, 13, 1))
        d = 255 - v
        np.testing.assert_array_equal(fuse(v, d, "dp"), d)
        np.testing.assert_array_equal(fuse(v, v, "mix"), v)
        np.testing.assert_array_equal(fuse(v, v, "detail"), v)
        m = np.zeros_like(v, dtype=bool)
        m[:, 2:6, 2:6] = True
        m[0, 3, 3] = False
        f = focus_curve(v, m)
        np.testing.assert_allclose(f[1:], round(17.5 / 255.0, 5))
        with self.assertRaises(ValueError):
            focus_curve(v, np.zeros_like(m))
        flow = np.zeros((2, 2, 13, 18, 2), "f")
        updated = revisit(m, flow)
        self.assertFalse(m[0, 3, 3])
        self.assertTrue(updated[0, 3, 3])
        np.testing.assert_array_equal(updated[1:], m[1:])
        flow[0, 1, 3, 3, 0] = 9
        self.assertFalse(revisit(m, flow)[0, 3, 3])

    def test_layer_count_is_locked_over_the_whole_clip(self):
        track = np.zeros((6, 48, 60), bool)
        track[:, :, 18:30] = True
        q = np.full(track.shape, 48, "uint8")
        q[track] = 180
        q[:, :, 40:49] = 242
        idx, levels, subject = stratify(q, track, 48 / 255, 180 / 255)
        np.testing.assert_allclose(levels, [242 / 255, 180 / 255, 48 / 255], atol=1.0e-6)
        self.assertEqual(subject, 1)
        self.assertTrue((idx[track] == subject).all())
        self.assertTrue((idx[:, :, 42:47] == 0).all())
        idx2, d2, _ = stratify(q, track, 48 / 255, 180 / 255, binary=True)
        self.assertEqual(len(d2), 2)
        np.testing.assert_array_equal(idx2, ~track)
        with self.assertRaises(ValueError):
            background_centres(np.zeros(256), 0.0, 1.0)

    def test_clipped_disparity_controls_keep_one_identity(self):
        q = np.full((5, 28, 32), 80, np.uint8)
        track = np.zeros_like(q, bool)
        track[:, 3:10, 8:20] = True
        q[track] = 158
        idx, d, _ = stratify(q, track, 80 / 255, 158 / 255)
        self.assertEqual(d.size, 2)
        np.testing.assert_array_equal(idx, ~track)
        with self.assertRaises(ValueError):
            stratify(q, np.ones_like(track), 80 / 255, 158 / 255)
        with self.assertRaises(ValueError):
            stratify(q, track, 0.5, 0.5)

    def test_motion_fallback(self):
        img = np.full((7, 48, 72, 3), 80, np.uint8)
        q = np.full(img.shape[:3], 100, np.uint8)
        point, numbers = motion_seed(img, q, np.full(7, 0.4))
        self.assertLess(np.linalg.norm(np.asarray(point) - [36, 24]), 2)
        self.assertTrue(np.isfinite(numbers["motion"]))
        with self.assertRaises(ValueError):
            motion_seed(img[:5], q, np.full(7, 0.4))


class Scene(unittest.TestCase):
    def test_auxiliary_vote_preserves_abstention_and_shape(self):
        x, bank = sensor()
        bank[:, 2, 5] = 0
        bank[..., 3:6, 4:8] = 0
        net = Witness(update=True)
        read = ValueConfidence()
        with torch.no_grad():
            torch.nn.init.normal_(net.dec[-1].weight, 0, 0.05)
            base = OpticalGS()(x)
            a = net(base, x, bank)
            b = net(base, x, bank, confidence=read)
            r = net(base, x, bank.flip(1), confidence=read)
            self.assertTrue((b.weights[:, 2] == 0).all())
            self.assertTrue((b.weights[..., 3:6, 4:8] == 0).all())
            torch.testing.assert_close(a.weights.sum(1), b.weights.sum(1), atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(a.base.d, b.base.d)
            torch.testing.assert_close(a.base.gs, b.base.gs)
            torch.testing.assert_close(a.base.alpha, b.base.alpha)
            torch.testing.assert_close(a.opacity, b.opacity)
            torch.testing.assert_close(b.weights, r.weights.flip(1))
            torch.testing.assert_close(b.background(), r.background())
            torch.testing.assert_close(a.pinhole(), b.pinhole(), atol=1e-6, rtol=0.0)
            self.assertTrue((a.weights - b.weights).abs().max() > 1e-5)
            self.assertTrue(torch.isfinite(b.background()).all())

    def test_rejection_and_response(self):
        x, bank = sensor()
        base = OpticalGS()(x)
        model = Witness(update=True)
        with torch.no_grad():
            torch.nn.init.normal_(model.dec[-1].weight, 0, 0.15)
        y = model(base, x, bank)
        self.assertTrue(torch.all(y.base.d[:, 0] >= y.base.d[:, 1]))
        self.assertTrue(torch.all(y.base.d[:, :1] >= y.disparity))
        self.assertTrue(torch.all(y.opacity <= 1.0))
        tmp = model(base, x, bank.flip(1))
        torch.testing.assert_close(y.opacity, tmp.opacity)
        torch.testing.assert_close(y.background(), tmp.background())
        torch.testing.assert_close(display(y.pinhole()), x[:, :3].float() / 255, atol=2.0e-6, rtol=0.0)
        for same in (True, False):
            reject = bank.clone()
            if same:
                reject[:, :, :3] = x[:, None, :3]
            else:
                reject[:, :, 5] = 0
            null = model(base, x, reject)
            self.assertEqual(null.opacity.max(), 0)
            torch.testing.assert_close(null.background(), base.bg)
            torch.testing.assert_close(null.base.gs, base.gs)
            torch.testing.assert_close(null.base.d, base.d)

    def test_learned_null_and_uniform_support(self):
        x, bank = sensor()
        base = OpticalGS()(x)
        model = Witness(update=True, reducer="uniform")
        bank[:, 0, 5] = 0
        bank[:, 1:, :3] = x[:, None, :3] ^ 17
        u = model(base, x, bank)
        self.assertTrue((u.weights[:, 0] == 0).all())
        torch.testing.assert_close(u.weights[:, 1], u.weights[:, 2])
        self.assertTrue((u.weights.sum(1) < 1).all())

    def test_temporal_query_preserves_exposure(self):
        x, bank = sensor()
        x = x.expand(2, -1, -1, -1).contiguous()
        bank = bank.expand(2, -1, -1, -1, -1).contiguous()
        base = OpticalGS()(x)
        net = ExposureQuery()
        with torch.no_grad():
            torch.nn.init.normal_(net.fuse[-1].weight, 0, 0.04)
        scene, _ = net(base, x, bank)
        torch.testing.assert_close(display(scene.pinhole()), x[:, :3].float() / 255, atol=4.0e-6, rtol=0.0)
        bank[:, :, 5] = 0
        empty, _ = net(base, x, bank)
        for attr in ["fg", "bg", "d", "gs", "alpha"]:
            torch.testing.assert_close(getattr(empty, attr), getattr(base, attr))

    def test_cap_keeps_partial_coverage_and_does_not_modify_low_alpha(self):
        opacity = torch.tensor([0.1, 0.97, 0.98, 0.99, 0.999]).view(1, 1, 1, 5)
        bg = torch.ones(1, 3, 1, 5)
        bound = protect_backing(bg * 0, bg, opacity)
        self.assertTrue((bound - opacity <= 0.010001).all())
        torch.testing.assert_close(bound[:, :, :, :3], opacity[:, :, :, :3])
        torch.testing.assert_close(bound[:, :, :, 3:], torch.ones_like(bound[:, :, :, 3:]))
        torch.testing.assert_close(protect_backing(bg, bg, opacity), opacity)

    def test_individual_ray_moments(self):
        x, bank = sensor()
        base = OpticalGS()(x)
        scene = Witness(update=True)(base, x, bank)
        disk = torch.tensor([[0.0, 0.0], [0.4, 0.3], [-0.4, -0.3]])
        settings = torch.tensor([[1.0, 5.0], [0.0, 5.0]])
        field = aperture_fields(scene, settings, disk, base_mode="pull")
        color, weights = render(scene, settings, disk, rays=True, base_mode="pull", obs_mode="merged")
        raw = render(scene, settings, disk, per_ray=True, base_mode="pull", obs_mode="merged")
        self.assertEqual(tuple(field.shape), (2, 3, 3, 24, 36))
        torch.testing.assert_close(raw.mean(1), color)
        torch.testing.assert_close(field[:, :, 1:], weights, rtol=1.0e-5, atol=1.0e-6)
        a = scene.base.alpha
        d = scene.base.d
        expected = a * d[:, :1] + (1.0 - a) * d[:, 1:2]
        torch.testing.assert_close(field[:, 0, 0], expected[0].expand(2, -1, -1), atol=5.0e-6, rtol=0.0)
        with self.assertRaises(ValueError):
            render(scene, settings, disk, per_ray=True, rays=True)

    def test_isotropic_control(self):
        torch.manual_seed(9)
        d = torch.rand(9, 9, dtype=torch.float64)
        p = torch.rand(6, 9, 9, dtype=d.dtype) * 2 - 1
        radius = 5.0
        xyz, _, _, den, vol = bounded_sheet(d, p)
        _, _, _, same, flat = disk_average_sheet(d, p, radius)
        torch.testing.assert_close(same, den)
        x, y, z = xyz.unbind(-1)

        def delta(a, b):
            j = torch.zeros((len(x), 2, 3), dtype=d.dtype)
            j[:, 0, 0] = j[:, 1, 1] = 9 / z
            j[:, 0, 2] = (a - 9 * x) / z.square()
            j[:, 1, 2] = (b - 9 * y) / z.square()
            return j @ (vol - flat) @ j.transpose(-2, -1)

        a = radius / math.sqrt(2.0)
        self.assertGreater(delta(a, 0).abs().max(), 1.0e-5)
        residual = -torch.eye(2, dtype=d.dtype) * (a * 1.0e-4) ** 2
        torch.testing.assert_close(
            delta(a, 0) + delta(0, a), residual.expand(len(x), 2, 2), rtol=0.0, atol=1.0e-9
        )

    @unittest.skipUnless(os.environ.get("OPPO_TEST_GS_CUDA") == "1", "Explicit GPU opt-in")
    def test_optics_updates_both_modules(self):
        x, bank = sensor("cuda")
        encoder = OpticalGS().cuda()
        model = Witness(update=True).cuda()
        base = encoder(x)
        y = model(base, x, bank)
        disk = torch.tensor([[0.7, 0.1], [-0.7, -0.1], [0.0, 0.5], [0.0, -0.5]], device="cuda")
        controls = disk.new_tensor([[1.0, 4.0], [0.0, 5.0]])
        exposed, coverage = render(y, controls, disk, obs_mode="merged", rays=True, chunk=3)
        self.assertEqual(coverage.shape, (2, 4, 2, 24, 36))
        self.assertTrue((coverage >= -1e-6).all() and (coverage <= 1.00001).all())
        with torch.no_grad():
            closed = render(y, controls[:1] * 0, disk[:1], obs_mode="merged")
            torch.testing.assert_close((display(closed) * 255).round(), x[:, :3].float(), rtol=0, atol=0)
        exposed.square().mean().backward()
        for layer in (model.dec[-1], model.attend, encoder.attributes):
            grad = layer.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().max().item(), 0.0)
        self.assertGreater(encoder.attributes.weight.grad[2:].abs().max().item(), 0.0)

    @unittest.skipUnless(os.environ.get("OPPO_TEST_GS_CUDA") == "1", "Explicit GPU opt-in")
    def test_optical_stack_and_direction(self):
        x, q, d, bank = planes("cuda")
        model = LayerQuery().cuda()
        y = model(x, q, d, bank)
        disk = d.new_tensor([[0.4, 0.15], [0.7, -0.6], [-0.4, -0.15], [-0.7, 0.6]])
        zero = render_stack(y, d, d[0], d.new_zeros(()), disk, show_weights=True)
        torch.testing.assert_close(zero[:3], x, rtol=0.0, atol=1.0e-5)
        out = render_stack(y, d, d[1], d.new_tensor(7.0), disk, show_weights=True, chunk=2)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue((out[3:] <= 1.00001).all())
        out[:3].square().mean().backward()
        for layer in (model.decode[-1], model.query, model.key[-1]):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().max().item(), 0.0)


class WindowCheck(unittest.TestCase):
    def test_scale_uses_corresponding_pixels(self):
        from src.ff_video_priors import relative_scale

        a = np.array([0.0, 20, 10, 1, np.inf, 1, np.nan], dtype="f")
        b = np.array([3.0, 5, 2, 2, 1, 0, 3], dtype="f")
        r = relative_scale(a, b)
        self.assertEqual(r["count"], 3)
        self.assertEqual(r["ratio"], 4.0)
        self.assertAlmostEqual(r["p10"], 1.2)
        self.assertAlmostEqual(r["p90"], 4.8)
        with self.assertRaises(ValueError):
            relative_scale(a, b[:-1])
        with self.assertRaises(ValueError):
            relative_scale(a, np.zeros_like(a))

    def test_gate_uses_the_complete_subject_interior(self):
        from src.ff_video_priors import choose_prior, focus_cost

        mask = np.zeros((2, 20, 20), dtype=bool)
        mask[0, 2:11, 2:11] = True
        mask[1, 2:12, 2:12] = True
        field = np.zeros(mask.shape, "uint8")
        field[0, 6, 6] = 255
        field[1, 6:8, 6:8] = 51
        cost = focus_cost(field, mask, [1.0, 0.0], 5.0)
        self.assertAlmostEqual(cost, 0.8)
        self.assertEqual(choose_prior({"dpL": 1.0, "vda": 0.1}), {"primary": "dpL", "secondary": "vda"})
        self.assertEqual(choose_prior({"dpL": 1.01, "vda": 2.0})["primary"], "vda")
        self.assertEqual(choose_prior({"dpL": None, "vda": None})["primary"], "vda")
        self.assertIsNone(focus_cost(field, ~np.ones_like(mask), [1.0, 0.0], 5.0))


class SubjectAlternatives(unittest.TestCase):
    def test_points_respect_original_maximum_and_connectivity(self):
        from src.ff_semantic_seed import automatic_points, rank

        cue = np.zeros((10, 20), dtype=np.float32)
        cue[2:8, 1:6] = 0.8
        cue[4, 4] = 1.0
        cue[4, 16:18] = 0.97
        points = automatic_points(cue, (100, 200))
        self.assertEqual(points[0], [45, 45])
        self.assertEqual(len(points), 3)
        self.assertTrue(all(x < 60 for x, y in points))
        self.assertEqual(rank(cue, (100, 200)), rank(cue, (100, 200), multiple=True)[0])
        cue.fill(0)
        cue[2, 3] = 1
        self.assertEqual(automatic_points(cue, (100, 200)), [[35, 25]])

    def test_cover_is_directional_and_whole_clip(self):
        from src.ff_semantic_seed import consistent_support

        single = np.zeros((6, 17, 17), bool)
        single[:, 3:6, 4:7] = True
        extended = single.copy()
        extended[:, :, 8:] = True
        self.assertTrue(consistent_support(single, extended, [], [])["use_expanded"])
        self.assertFalse(consistent_support(extended, single, [], [])["use_expanded"])
        self.assertFalse(consistent_support(single, extended, [], [2])["use_expanded"])
        extended[1:, :, :8] = False
        x = consistent_support(single, extended, [], [])
        self.assertFalse(x["use_expanded"])
        self.assertAlmostEqual(x["retained"], 1 / 6)
        with self.assertRaises(ValueError):
            consistent_support(single, extended[0], [], [])


class QueryOcclusion(unittest.TestCase):
    def test_circular_expansion_with_local_max_and_border(self):
        from route3_ff_query.occlusion import spread

        rng = np.random.default_rng(6)
        for _ in range(6):
            radius = rng.uniform(0, 5, (19, 16))
            sites = rng.random(radius.shape) < 0.02
            sites[0, 0] = True
            result = np.zeros_like(sites)
            iy, ix = np.indices(radius.shape)
            for y, x in zip(*np.nonzero(sites), strict=True):
                r = radius[max(0, y - 4) : y + 5, max(0, x - 4) : x + 5].max()
                result |= (iy - y) ** 2 + (ix - x) ** 2 <= r * r
            np.testing.assert_array_equal(spread(sites, radius), result)
        np.testing.assert_array_equal(spread(sites, np.zeros_like(radius)), sites)

    def test_ray_decomposition_detects_a_helpful_and_a_harmful_group(self):
        from route3_ff_query.occlusion_b import attribute, partition

        gt = torch.full((3, 3, 2, 2), 0.5)
        off = gt.clone()
        off[0] = 0.0
        on = gt.clone()
        on[1] = 0.3
        ids = torch.arange(3)[:, None, None].expand(3, 2, 2)
        value = attribute(off, on, gt, partition(ids == 0, ids == 1), {"full": ids[0] == 0})["full"]
        self.assertGreater(value["recover"], 0)
        self.assertLess(value["foreground"], 0)
        self.assertAlmostEqual(value["rest"], 0)
        self.assertAlmostEqual(value["before"] - value["after"], value["recover"] + value["foreground"])
        with self.assertRaises(ValueError):
            partition(ids == 0, ids != 1)

    def test_only_donor_that_can_see_through_the_edge_counts(self):
        from route3_ff_query.occlusion_motion import reveal_at

        alpha = torch.zeros(1, 1, 9, 9)
        alpha[:, :, :, :5] = 1.0
        velocities = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        depths = [1.0, 0.0]
        xy = torch.tensor([[4.0, 4.0]])
        rays = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])

        def sample(speed, offset, others):
            return reveal_at(xy, [alpha], speed, depths, offset, 0.0, others, 0.0, 0.0, 1.0)[:, 0]

        torch.testing.assert_close(sample(velocities, rays, [-1]), torch.tensor([0.5, 0.5]))
        torch.testing.assert_close(sample(velocities, rays, [1]), torch.tensor([0.5, 0.0]))
        torch.testing.assert_close(sample(velocities, rays * 0, [-1]), torch.zeros(2))
        torch.testing.assert_close(sample(velocities * 0, rays, [-1, 1]), torch.tensor([0.5, 0.0]))

    def test_visible_fraction_and_query_penalty(self):
        from route3_ff_query.occlusion import measurements, overview, ssim_field

        target = np.zeros((20, 20, 3), "f")
        off = target.copy()
        off[3, 5] = 1.0
        on = target.copy()
        on[4, 6] = 1.0
        weight = np.zeros((20, 20), "f")
        weight[3, 5] = 0.5
        weight[4, 6] = 1 / 16
        m = measurements(target, {"off": off, "on": on}, {"weighted": weight})
        report = overview([m])["on"]["weighted"]
        self.assertAlmostEqual(report["drop_percent"], 87.5)
        self.assertAlmostEqual(report["added_percent"], 12.5)
        self.assertAlmostEqual(report["gain"]["pooled"], 10 * np.log10(8))
        np.testing.assert_allclose(ssim_field(on, on), np.ones_like(weight), atol=1e-4)


class AngularControls(unittest.TestCase):
    def test_prompt_file_cannot_shadow_the_render_record(self):
        from route3_ff_query.more_inputs import prompt_stem

        self.assertEqual(prompt_stem("vda"), "cluster")
        for prior in ("vda", "dpL"):
            self.assertNotEqual(prompt_stem(prior), "cluster-" + prior)
        self.assertNotEqual(prompt_stem("vda"), prompt_stem("dpL"))

    def test_pupil_selection_uses_normalized_lens_coordinates(self):
        from route3_ff_query.replay import select_light

        from src.aperture_renderer import aperture_disk

        coords = aperture_disk(16, 1.0, device="cpu", dtype=torch.float32)
        views = torch.randn(16, 3, 9, 4)
        left = select_light(views, coords, "left")
        right = select_light(views, coords, "right")
        torch.testing.assert_close(left, views[coords[:, 0] < 0].mean(0))
        torch.testing.assert_close((left + right) / 2, select_light(views, coords))
        torch.testing.assert_close(views[-1], select_light(views, coords, index=16))
        with self.assertRaises(ValueError):
            select_light(views, coords, index=0)
        with self.assertRaises(ValueError):
            select_light(views, coords, "left", 1)

    def test_background_interval_holds_per_ray(self):
        from route3_ff_query.ray_identity import trial_error

        from src.ff_optical_gs import display

        T = torch.tensor([0.0, 0.25, 0.9]).reshape(3, 1, 1)
        pred = T[:, None].expand(3, 3, 1, 1) * 0.5
        truth = torch.tensor([0.3, 0.5, 0.25]).reshape(3, 1, 1, 1).expand_as(pred)
        lo = torch.zeros_like(pred)
        metrics = trial_error(truth, pred, lo, T, pred, pred)
        expected = display(truth) - display(torch.minimum(truth, T[:, None]))
        torch.testing.assert_close(metrics["sse_free"], expected.square().mean(1))
        self.assertLess(metrics["sse_free"][-1].item(), 1.0e-8)
        with self.assertRaises(ValueError):
            trial_error(truth, pred + 1.0, lo, T, pred, pred)

    def test_half_aperture_sign_and_count(self):
        from route3_ff_query.pupil_eval import contrast, score_setting

        disk = torch.tensor([[1.0, 0.0], [-1.0, 0.0]] * 4)
        disk = torch.cat((disk, -disk))
        field = (disk[:, 0] > 0).float().view(16, 1, 1, 1).expand(16, 3, 7, 5)
        halves, response = contrast(field, disk)
        torch.testing.assert_close(halves.mean(0), field.mean(0))
        self.assertTrue((response == 1.0).all())
        with self.assertRaises(ValueError):
            contrast(field, disk.abs())
        mask = torch.ones((7, 5), dtype=torch.bool)
        foreground = field[:, 0]
        score = score_setting(
            field, foreground, field, mask, disk, (foreground, foreground.bool() | True, foreground < 0.5)
        )
        self.assertEqual(score["individual_edge"], [16 * 35, 0.0])
        self.assertEqual(score["halves"], [2 * 35, 0.0])
        self.assertEqual(score["response"], [35, 0.0])
        self.assertEqual(score["recoverable"], [8 * 35, 0.0])
        self.assertEqual(score["switch_order_error"], [8 * 35, 0.0])
        self.assertEqual(score["flip_response"], [35, 140.0])

    def test_orientation_keeps_total_width_and_matches_projection_jacobian(self):
        from src.ff_query_surfaces import axial_variants, split_variance

        torch.manual_seed(321)
        d = torch.rand(11, 15, dtype=torch.float64)
        p = torch.rand(6, 11, 15, dtype=d.dtype) * 2 - 1
        native, tangent, strength = split_variance(d, p)
        width = d.shape[1]
        for x, y in [(0.0, 0.0), (1.7, -2.3), (-4.2, -1.9)]:
            point = d.new_tensor([x, y])
            variants = axial_variants(point)
            traces = variants.diagonal(dim1=-2, dim2=-1).sum(-1)
            torch.testing.assert_close(traces, point.square().sum().expand(3))
            torch.testing.assert_close(variants[1] @ point, torch.zeros_like(point))
            self.assertGreaterEqual(torch.linalg.eigvalsh(variants).min().item(), -1.0e-10)
            position = native[0]
            jacobian = d.new_zeros(len(position), 2, 3)
            jacobian[:, 0, 0] = jacobian[:, 1, 1] = width / position[:, 2]
            jacobian[:, :, 2] = (point - width * position[:, :2]) / position[:, 2:3].square()
            delta = jacobian @ (native[-1] - tangent) @ jacobian.mT
            expected = (0.025 * torch.exp(2.5 * p[5].flatten())).square()
            torch.testing.assert_close(
                delta, expected[:, None, None] * variants[0], atol=1.0e-9, rtol=1.0e-9
            )
            torch.testing.assert_close(expected, strength * (width / position[:, 2]).square())


if __name__ == "__main__":
    unittest.main()
