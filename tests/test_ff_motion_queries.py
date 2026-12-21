import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from route3_ff_query.exposure import half_difference, reference_rays
from route3_ff_query.motion_scores import compare_transfer, regions
from route3_ff_query.motion_sequence_exposure import coverage, exposure
from route3_ff_query.motion_variants import ablations, agreement, read_frames, store_frames
from route3_ff_query.occlusion_motion import reveal_at
from src.aperture_renderer import srgb_to_linear
from src.ff_exposure_query import ExposureQuery
from src.ff_motion_cover import MotionCover, encode, evidence, line_support, supported, thin_support
from src.ff_motion_matte import fuse_alpha, stabilize
from src.ff_occluder_query import recover, retrieve, separate_motion
from src.ff_optical_gs import Layers, OpticalGS


class MotionQueries(unittest.TestCase):
    def test_dynamic_visibility_uses_both_times(self):
        black = np.zeros((1, 2, 3), np.uint8)
        white = np.full_like(black, 255)
        first = np.array([[1, 0]], dtype="f")
        final = np.array([[0, 0.5]], dtype="f")
        a = {"equal": black, "bad": white}
        b = {"equal": white, "bad": black}
        self.assertEqual(exposure(a, black, first, None)["bad"], [1., 1., 0., 0.])
        # Both early and late support matter. Error swings from +1 to -1.
        values = exposure(b, white, final, (first, black, a))
        self.assertEqual(values["bad"], [0.5, 0.5, 0.75, 1.5])
        self.assertEqual(values["equal"], [0.5, 0., 0.75, 0.])
        self.assertEqual(coverage(np.array([[255, 0]], np.uint8), final), [1, 0, 0, 1.5])

    def test_same_time_is_not_independent(self):
        bank = torch.zeros(1, 8, 10, 2, 3, dtype=torch.uint8)
        logits = torch.full((1, 9, 2, 3), -1e4)
        logits[:, [0, 1, 8]] = 1.0
        self.assertEqual(agreement(bank, logits).max().item(), 0)
        logits[:, 2] = 1.0
        self.assertTrue(torch.allclose(agreement(bank, logits), torch.ones(1, 1, 2, 3)))
        bank[:, 2, :3] = 255
        self.assertLess(agreement(bank, logits).max().item(), 0.01)
        logits[:, :8] = -1e4
        self.assertEqual(agreement(bank, logits).max().item(), 0)

    def test_counterfactuals_share_pinhole(self):
        torch.manual_seed(32)
        x = torch.randint(0, 256, (1, 5, 20, 28), dtype=torch.uint8)
        b = torch.randint(1, 255, (1, 8, 10, 20, 28), dtype=torch.uint8)
        base = OpticalGS()(x)
        result, logits = ExposureQuery()(base, x, b)
        for _, arm in ablations(base, result, agreement(b, logits)):
            torch.testing.assert_close(arm.pinhole(), base.pinhole(), atol=1e-6, rtol=0)

    def test_pupil_sign(self):
        # A positive x displacement samples farther right on a defocused
        # front plane and farther left on a defocused rear plane.
        nodes = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        ramp = torch.linspace(0, 1, 21)[None, None].expand(3, 21, 21)
        opaque = torch.cat([ramp, torch.ones_like(ramp[:1])])
        front = reference_rays(opaque, ramp, nodes, 2)
        rear = reference_rays(opaque * 0, ramp, nodes, 2)
        a = half_difference(front, nodes)
        b = half_difference(rear, nodes)
        torch.testing.assert_close(a, -half_difference(front, -nodes))
        self.assertAlmostEqual(float(a[1, 0, 0, 10, 10]), 0.1, places=5)
        self.assertAlmostEqual(float(b[0, 0, 0, 10, 10]), -0.1, places=5)
        self.assertLess(a[0].abs().max().item(), 1e-6)
        self.assertLess(b[1].abs().max().item(), 1e-6)
        self.assertLess(b[:, 1].abs().max().item(), 1e-6)

    def test_colour_storage_lossless(self):
        a = np.arange(256, dtype=np.uint8)
        b = a[::-1].copy()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "images.npz"
            store_frames(folder, {"off": a, "on": b})
            for key, original in [("off", a), ("on", b)]:
                np.testing.assert_array_equal(read_frames(folder)[key], original)
            with self.assertRaises(FileExistsError):
                store_frames(folder, {"off": b})
            np.testing.assert_array_equal(read_frames(folder)["off"], a)
            self.assertEqual(list(folder.parent.iterdir()), [folder])

    def test_comparison_uses_signed_arithmetic(self):
        new = np.array([255, 0, 3], np.uint8)
        old = np.array([0, 255, 4], np.uint8)
        self.assertEqual(compare_transfer(new, old), [3, 511, 255, 2])
        masks = regions({"whole": np.array([[.5, .7, 0]]), "seen": np.array([[.25, 0., 0.]]),
                         "ob": np.array([[1, 1, 0]])}, 0)
        np.testing.assert_array_equal(masks["ob_disabled"], [False, True, False])
        np.testing.assert_allclose(masks["unobserved"], [.25, .7, 0])

    def test_subject_motion_evidence(self):
        torch.manual_seed(738)
        rgb = torch.rand(5, 3, 48, 64)
        mask = torch.ones(5, 1, 48, 64)
        flow = torch.randn(4, 48, 64, 2)
        cue = evidence(rgb, mask, flow)
        self.assertEqual(tuple(cue.shape), (1, 16, 48, 64))
        idx = [3, 2, 0, 1]
        order = [0, *[x + 1 for x in idx]]
        torch.testing.assert_close(cue, evidence(rgb[order], mask[order], flow[idx]))
        same = evidence(rgb[:1].expand_as(rgb), mask, torch.zeros_like(flow))
        self.assertLess(same[:, [1, 3, 4, 5, 6, 7]].max().item(), 2e-5)
        self.assertTrue(torch.isfinite(evidence(rgb, mask * 0, flow)).all())
        sensor = encode(rgb[:1], mask[:1], mask[:1] * 0, cue)
        head = MotionCover()
        with torch.no_grad():
            head.last.weight.normal_(std=0.2)
        estimate = head(sensor)
        truth = srgb_to_linear(sensor[:, :3].float() / 255)
        observed = estimate.premultiplied + (1 - estimate.opacity) * estimate.behind
        torch.testing.assert_close(observed, truth, atol=1e-6, rtol=0)
        first = head(sensor, temporal=False)
        sensor[:, 5:] = 0
        torch.testing.assert_close(first, head(sensor))

    def test_crossing_geometry_excludes_other_objects(self):
        track = np.zeros((140, 180), bool)
        track[45:110, 52:140] = True
        alpha = np.zeros_like(track, dtype="f")
        alpha[:, 101:107] = 1
        alpha[:44, 40:80] = 1
        alpha[:, 1:4] = 1
        components = thin_support(alpha, track)
        np.testing.assert_array_equal(components > 0, (alpha > 0) & (np.arange(180) >= 100)[None])
        np.testing.assert_array_equal(thin_support(alpha.T, track.T), components.T)
        self.assertEqual(thin_support(alpha, track & False).max(), 0)
        d = torch.linspace(0.1, 0.9, len(alpha))[None, None, :, None].expand(1, 1, *alpha.shape)
        x = MotionCover()(torch.zeros(1, 21, 32, 32, dtype=torch.uint8))
        x = x._replace(opacity=torch.from_numpy(alpha)[None, None], lead=d)
        keep, tied, _ = supported(x, components, constant=True)
        torch.testing.assert_close(tied[keep > 0], torch.full_like(tied[keep > 0], 0.5))

    def test_crossed_lines_exclude_unconnected_surfaces(self):
        track = np.zeros((156, 184), bool)
        track[33:120, 46:143] = True
        alpha = np.zeros_like(track, dtype="f")
        alpha[:, 97:103] = 1
        alpha[70:78, 5:164] = 1
        alpha[:22, 16:65] = 1
        active = line_support(alpha, track) > 0
        self.assertFalse(active[:22, 16:65].any())
        self.assertFalse(active[alpha < 0.5].any())
        self.assertGreater(active[:, 97:103].sum(), 300)
        self.assertGreater(active[70:78].sum(), 300)
        self.assertEqual(line_support(alpha, track & False).max(), 0)

    def test_motion_gate_requires_two_independent_changes(self):
        components = np.zeros((48, 64), dtype="i")
        components[:, 12:16] = 1
        components[:, 28:32] = 2
        track = torch.ones(5, 1, 48, 64)
        flow = torch.zeros(4, 2, 48, 64)
        flow[:, 0] = 3
        rgb = torch.zeros(5, 3, 48, 64)
        rgb[0, :, :, 12:16] = rgb[0, :, :, 28:32] = 1
        rgb[1:, :, :, 15:19] = 1
        rgb[1:4, :, :, 31:35] = 1
        self.assertFalse(separate_motion(components, rgb, track, flow).any())
        rgb[3].zero_()
        selected = separate_motion(components, rgb, track, flow)
        np.testing.assert_array_equal(selected > 0, components == 2)
        flow[:, 0] = 80
        self.assertFalse(separate_motion(components, rgb, track, flow).any())

    def test_retrieval_preserves_geometry_and_pinhole(self):
        h, w = 64, 88
        ray = torch.zeros(1, 1, h, w)
        ray[..., 43:47] = 1
        x = torch.linspace(0, 1, w)[None, None, None].expand(5, 3, h, w)
        mask = torch.ones(5, 1, h, w)
        mask[..., h // 2:, :] = 0
        flow = torch.zeros(4, 2, h, w)
        flow[:, 0] = 10
        flow[:, 0, :, 43:47] = 0
        hit, far = retrieve(x, mask, flow, -flow, ray)
        self.assertGreater(hit.weight[0, 0, 10, 44].item(), 0.5)
        self.assertGreater(far.weight[0, 0, 54, 44].item(), 0.5)
        self.assertFalse(hit.weight[~ray.bool()].any())
        self.assertFalse(far.weight[~ray.bool()].any())
        alpha = mask[:1]
        scene = Layers(
            x[:1] * alpha, x[:1], alpha, x[:1, :2], x[:1].repeat(1, 4, 1, 1), x[:1, :2],
            blocker=(torch.cat((x[:1] * ray, ray), dim=1)[0], ray[0, 0] + 1),
        )
        after = recover(scene, hit, far)
        shuffled = recover(scene, hit, far, shuffle=True)
        for variant in (after, shuffled):
            torch.testing.assert_close(variant.pinhole(), scene.pinhole(), rtol=0, atol=1e-6)
            self.assertIs(variant.alpha, scene.alpha)
            self.assertIs(variant.gs, scene.gs)
            self.assertIs(variant.d, scene.d)
            self.assertIs(variant.blocker[1], scene.blocker[1])
            torch.testing.assert_close(variant.blocker[0][3], scene.blocker[0][3])
            torch.testing.assert_close(variant.bg * (1 - ray), scene.bg * (1 - ray))
        self.assertGreater((after.bg - shuffled.bg).abs().max().item(), 0.01)
        self.assertGreater((after.fg - shuffled.fg).abs().max().item(), 0.01)

    def test_coverage_consensus_requires_two_valid_times(self):
        a = np.array([[0, 255, 140, 255, 0]], dtype="uint8")
        aligned = np.array([[[255, 0, 190, 0, 255]], [[255, 0, 160, 0, 255]]], dtype="uint8")
        ok = np.ones_like(aligned, dtype=bool)
        ok[1, 0, 3:] = False
        np.testing.assert_array_equal(fuse_alpha(a, aligned, ok), [[255, 0, 140, 255, 0]])
        np.testing.assert_array_equal(fuse_alpha(a, aligned, ok & False), a)
        # Alignment uses independent originals and is invariant to time reversal.
        rgb = np.zeros((7, 48, 72, 3), np.uint8)
        mats = np.zeros((2, 7, 48, 72), np.uint8)
        mats[0, :, :, 30:35] = 255
        mats[0, 3] = 0
        mats[1, 3, :, 42:47] = 255
        fused = np.stack(list(stabilize(rgb, mats, offsets=(1, 2))), axis=1)
        self.assertEqual(fused[0, 3, 15, 33], 255)
        self.assertEqual(fused[1, 3, 15, 44], 0)
        reverse = np.stack(list(stabilize(rgb[::-1], mats[:, ::-1], offsets=(1, 2))), axis=1)
        np.testing.assert_array_equal(fused, reverse[:, ::-1])

    def test_material_trace_does_not_move_sensor(self):
        pos = torch.tensor([[4., 4.]])
        alpha = torch.zeros(1, 1, 9, 9)
        alpha[..., 4] = 1
        args = (pos, [alpha], torch.tensor([[0., 0.], [2., 0.]]), [1., 0.],
                torch.tensor([[1., 0., 0.5]]), 0, [-1], 0, 0.5, 2.0)
        saved = []
        a = reveal_at(*args)
        b = reveal_at(*args, trace=lambda *x: saved.append(x))
        torch.testing.assert_close(a, b)
        _, sensor, centre, mass = saved[0]
        torch.testing.assert_close(sensor, pos)
        torch.testing.assert_close(centre, torch.tensor([[[3.5, 4.]]]))
        torch.testing.assert_close(mass, torch.ones(1, 1))
