"""Rack focus must not move the recovered surfaces or brighten mixed pixels."""

import math
import unittest

import numpy as np
import torch

from src.ff_pupil import prefilter
from src.ff_rack import (
    Exposure,
    background_plane,
    observation,
    pull_curve,
    reframe,
    split_image,
    transport,
)


class LensTrack(unittest.TestCase):
    def test_variance_and_integral(self):
        from src.ff_rack import RASTER_EPS, basis

        ref_s, ref_a = basis("initial")
        s, a = basis("moment")
        self.assertAlmostEqual(s * s + RASTER_EPS, 1 / 6)
        self.assertAlmostEqual(a * s * s, ref_a * ref_s * ref_s)
        with self.assertRaises(ValueError):
            basis("unknown")

    def test_video_histogram_and_bounds(self):
        q = np.array([[[0, 13, 6, 173]], [[240, 12, 122, 230]]], dtype=np.uint8)
        m = np.zeros_like(q, bool)
        m[0, 0, 0] = True
        a = np.array([0.5, 0.5])
        self.assertEqual(background_plane(q, a, m), (12.5 / 255, 4))
        with self.assertRaises(ValueError):
            background_plane(q, a, np.ones_like(m))
        with self.assertRaises(ValueError):
            background_plane(q, a * np.nan, m)

    def test_focus_pull_and_return(self):
        a = np.full(9, 0.75)
        f, t = pull_curve(a, 0.25, 2, 8)
        r, s = pull_curve(a, 0.25, 8, 2)
        np.testing.assert_allclose(f[:2], 0.75)
        np.testing.assert_allclose(f[-2:], 0.25)
        np.testing.assert_allclose(f[4], 0.5)
        np.testing.assert_allclose(t, 1 - s)
        np.testing.assert_allclose(f, r[::-1])
        self.assertTrue(np.all(np.diff(f) <= 0))
        np.testing.assert_array_equal(pull_curve(a, 0.8, 1, 9)[0], a)
        for u, v in [(1, 1), (0, 9), (1, 10)]:
            with self.assertRaises(ValueError):
                pull_curve(a, 0.25, u, v)

    def test_fixed_response_and_missing_control(self):
        q = np.array([[[0, 101, 230]], [[0, 201, 180]], [[0, 151, 200]]], dtype=np.uint8)
        old = q.copy()
        mask = np.zeros_like(q, bool)
        mask[:, :, 1] = True
        anchors = np.array([101, 201, 151]) / 255
        for flat in (False, True):
            z, a, b = reframe(q, anchors, mask, 0, 8, 25, planes=flat)
            np.testing.assert_allclose((a - b) * 25, 8)
            np.testing.assert_allclose(z[:, 0, 1] / 255, a, atol=0.5 / 255)
            np.testing.assert_allclose(z[:, 0, 0] / 255, b, atol=0.5 / 255)
            if flat:
                np.testing.assert_array_equal(z[:, 0, 2], z[:, 0, 0])
            else:
                self.assertEqual(z[0, 0, 2], 255)
            np.testing.assert_array_equal(q, old)
        anchors[1] = 0
        z, a, b = reframe(q, anchors, mask, 0, 8, 25)
        self.assertAlmostEqual(z[1, 0, 1] / 255, b + 8 / 25 * 201 / 126, delta=0.5 / 255)
        with self.assertRaises(ValueError):
            reframe(q, anchors * 0, mask, 0, 8, 25)
        with self.assertRaises(ValueError):
            reframe(q, anchors, mask, 0, 26, 25)

    def test_public_lens_options_and_reversed_timeline(self):
        import sys
        from argparse import Namespace
        from pathlib import Path
        from unittest.mock import patch

        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
            from route3_ff_motion.rack_video import (
                check_focus_request,
                plan,
                validate_clip,
            )
        p = Namespace(
            rack_occluder=None,
            rack_weights=None,
            rack_focus=[6, 2],
            rack_radius=8.0,
            rack_flat=True,
            rack_target=None,
            limit=None,
            version=None,
            preset=None,
            geometry=None,
            neighbor_background=False,
            r1=None,
            background_radius=None,
            focus_first=False,
            f_number=2.0,
        )
        check_focus_request(p)
        self.assertEqual(p.preset, "local32")
        q, a, f, info = plan(p, None, np.ones((7, 8, 8), bool), 25)
        self.assertIsNone(q)
        np.testing.assert_allclose(info["subject_radius_px"], (a - f) * 17.5)
        np.testing.assert_allclose(info["subject_radius_px"][:2], 5.6)
        np.testing.assert_allclose(info["subject_radius_px"][-2:], 0.0)
        with self.assertRaises(ValueError):
            validate_clip(p, 5, 1280, 720)
        for k, v in [
            ("version", "A"),
            ("rack_target", 0.1),
            ("rack_radius", None),
            ("limit", 4),
            ("rack_focus", None),
            ("rack_focus", [1, 1]),
        ]:
            with self.assertRaises(ValueError):
                check_focus_request(Namespace(**{**vars(p), k: v}))

    def test_color_and_opacity_filter_agree(self):
        alpha = torch.rand(24, 32, 1)
        rgba = torch.cat((alpha * torch.tensor([1.0, 0.5, 0.25]), alpha), -1)
        r = torch.full((24, 32), 7.0)
        result = prefilter(rgba, r, 32, 1.35)
        torch.testing.assert_close(result[..., :3], prefilter(rgba[..., :3], r, 32, 1.35))
        torch.testing.assert_close(result[..., 0], result[..., 3])

    def test_centre_ray_with_incomplete_matte(self):
        from src.aperture_renderer import srgb_to_linear

        rng = torch.Generator().manual_seed(6)
        raw = torch.rand((1, 3, 35, 36), generator=rng)
        dist = torch.arange(36)[None, None, None].expand(1, 1, 35, 36).float() - 18
        signed = -4.0 * (dist < 0).float()
        alpha = (dist / 6.0 + 0.5).clamp(0, 1)

        def head(image, dist):
            return alpha, 1 - image, None

        for hard in (False, True):
            scene = split_image(head, raw, dist, signed, 0.6, 10.0, hard=hard)
            truth = srgb_to_linear(raw)[0].permute(1, 2, 0)
            torch.testing.assert_close(observation(scene), truth, atol=2e-6, rtol=0)
            for q in (0.0, 0.25, 0.6):
                result = transport(scene, q, stop=float("inf"), methods=("forward", "pull"))
                torch.testing.assert_close(result["forward"], truth, atol=2e-6, rtol=0)
                torch.testing.assert_close(result["pull"], truth, atol=2e-6, rtol=0)
            with self.assertRaises(ValueError):
                transport(scene, 0.7)

    def test_one_pupil_and_opposite_directions(self):
        # Independent averaging can overlook a correlation between transmittance
        # and background. At either focal endpoint one of the layers is fixed.
        n = 48
        step = (torch.arange(n)[:, None].expand(n, n) >= n // 2).float()
        scene = Exposure(
            torch.cat((torch.zeros(n, n, 3), step[..., None]), -1),
            step[..., None].repeat(1, 1, 3),
            torch.full((n, n), 6.0),
            0.8,
            10.0,
        )
        opts = {"methods": ("pull", "independent"), "samples": 32}
        for q in (0.8, 0.2):
            results = transport(scene, q, **opts)
            torch.testing.assert_close(results["pull"], results["independent"], atol=2e-6, rtol=0)
        both = transport(scene, 0.5, **opts)
        self.assertGreater(float((both["pull"] - both["independent"]).abs().max()), 0.12)
        self.assertGreater(
            float(both["pull"][n // 2, n // 2, 0]), float(both["independent"][n // 2, n // 2, 0])
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires gsplat")
    @torch.inference_mode()
    def test_forward_refocus_moves_only_the_lens(self):
        n = 64
        p = torch.zeros(n, n, 4, device="cuda")
        p[n // 2, n // 2] = 1.0
        b = torch.zeros(n, n, 3, device="cuda")
        b[14, 14] = 1.0
        scene = Exposure(p, b, torch.full((n, n), 6.0, device="cuda"), 0.8, 10.0)
        keep = tuple(x.clone() for x in scene[:3])
        near = transport(scene, 0.8)["forward"]
        far = transport(scene, 0.2)["forward"]
        for x, y in zip(scene[:3], keep, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        self.assertGreater(float(near[n // 2, n // 2, 0]), 0.8)
        self.assertGreater(float(far[14, 14, 0]), 0.8)
        self.assertLess(float(far[n // 2, n // 2, 0]), 0.04)
        self.assertLess(float(near[14, 14, 0]), 0.04)
        for y in near, far:
            self.assertTrue(torch.isfinite(y).all())
        for target in (0.8, 0.5, 0.2):
            image = transport(scene, target, footprint="moment")["forward"]
            if target == 0.8:
                self.assertGreater(float(image[n // 2, n // 2, 0]), 0.8)
            if target == 0.2:
                self.assertGreater(float(image[14, 14, 0]), 0.8)
            back = transport(scene, target, stop=math.inf, footprint="moment")["forward"]
            torch.testing.assert_close(back, observation(scene), atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires gsplat")
    @torch.inference_mode()
    def test_opaque_grid_does_not_modulate_constant_color(self):
        from src.ff_rack import Blocker

        n = 48
        color = torch.tensor([0.4, 0.3, 0.1], device="cuda").expand(n, n, 3).contiguous()
        g = torch.Generator(device="cuda").manual_seed(80)

        def mixed():
            a = torch.rand((n, n, 1), device="cuda", generator=g)
            return torch.cat((a * color, a), -1)

        depth = torch.full((n, n), 4.0, device="cuda")
        atlas = Exposure(mixed(), color, depth, 0.65, 15.0, Blocker(mixed(), depth))
        for k in ("initial", "moment"):
            pred = transport(atlas, 0.46, footprint=k)["forward"]
            torch.testing.assert_close(pred, color, atol=5.0e-6, rtol=0)


class NearSurface(unittest.TestCase):
    def test_expansion_follows_only_connected_supported_component(self):
        from src.ff_rack_near import adaptation_maps

        track = np.zeros((160, 320), bool)
        track[40:90, 60:240] = True
        track[:, 154:161] = False
        alpha = np.zeros_like(track, "f")
        alpha[:, 154:161] = 1.0
        alpha[:, 250:258] = 1.0
        trial = adaptation_maps(track, alpha, np.zeros_like(alpha))
        self.assertEqual(trial["gap"][10, 157], 0)
        self.assertAlmostEqual(trial["component"][10, 157], 1.0, places=5)
        self.assertEqual(trial["component"][60, 254], 0)
        confirmed = adaptation_maps(track, alpha, alpha)
        np.testing.assert_array_equal(confirmed["uncertain"], 0)
        with self.assertRaises(ValueError):
            adaptation_maps(track[:10], alpha, alpha)

    def test_alternative_shape_compatible_weights_are_rejected(self):
        from src.ff_near import NearLayer

        a = NearLayer()
        b = NearLayer(infer_missing=True)
        with self.assertRaises(RuntimeError):
            a.load_state_dict(b.state_dict())
        with self.assertRaises(RuntimeError):
            b.load_state_dict(a.state_dict())

    def test_gate_requires_supported_occlusion_over_time(self):
        from src.ff_rack_near import use_blocker

        mask = np.zeros((4, 180, 320), bool)
        mask[:, 30:150, 80:240] = True
        mask[:, :, 156:164] = False
        d = np.where(mask, 160, 80).astype("uint8")
        x = np.full(4, 160.0 / 255)
        self.assertFalse(use_blocker(d, mask, x)[0])
        d[[0, 2, 3], :, 156:164] = 210
        self.assertFalse(use_blocker(d, mask, x)[0])
        d[1, :, 156:164] = 210
        enabled, counts = use_blocker(d, mask, x)
        self.assertTrue(enabled)
        self.assertGreater(min(counts), math.pi * 4)
        self.assertFalse(use_blocker(d[:2], mask[:2], x[:2])[0])
        mask[:, :, 164:] = False
        self.assertFalse(use_blocker(d, mask, x)[0])
        np.testing.assert_array_equal(d[:, :, 156:164], 210)

    def test_pinhole_recomposition_and_inactive_surface(self):
        from src.ff_rack_near import block

        g = torch.Generator().manual_seed(392)

        def tensor(*shape):
            return torch.rand(shape, generator=g)

        h, w = 32, 40
        a = tensor(h, w, 1)
        scene = Exposure(torch.cat((a * tensor(h, w, 3), a), -1), tensor(h, w, 3), tensor(h, w) * 4, 0.6, 16.0)
        opacity = torch.zeros(1, 1, h, w)
        s = tensor(1, 1, h, w) * 6
        clear = block(scene, opacity, s)
        torch.testing.assert_close(clear.foreground, scene.foreground, atol=0, rtol=0)
        torch.testing.assert_close(clear.backing, scene.backing, atol=0, rtol=0)
        torch.testing.assert_close(observation(clear), observation(scene), atol=0, rtol=0)
        opacity[..., 11:16] = 1
        opacity[..., 16:19] = 0.37
        layered = block(scene, opacity, s)
        self.assertTrue((layered.blocker.lead >= 0).all())
        torch.testing.assert_close(observation(scene), observation(layered), atol=2.0e-6, rtol=0)
        for target in (0.6, 0.35):
            closed = transport(layered, target, stop=float("inf"))["forward"]
            torch.testing.assert_close(closed, observation(scene), atol=2.0e-6, rtol=0)
            actual = transport(clear, target, methods=("pull",))["pull"]
            expected = transport(scene, target, methods=("pull",))["pull"]
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_premultiplied_nearest_layer_does_not_reveal_occluded_subject(self):
        from src.ff_rack import Blocker

        n = 32
        first = torch.zeros(n, n, 4)
        first[..., 1] = 1
        first[..., 3] = 1
        last = torch.zeros(n, n, 3)
        top = first[..., [1, 0, 2, 3]]
        layer = Exposure(first, last, torch.ones(n, n) * 3.0, 0.6, 10.0, Blocker(top, torch.ones(n, n) * 2.0))
        for target in (0.6, 0.3):
            img = transport(layer, target, methods=("pull",))["pull"]
            torch.testing.assert_close(img, top[..., :3], atol=3.0e-6, rtol=0)

    def test_sparse_visibility_fill_has_no_outside_color(self):
        from src.ff_layer_visibility import screen_fill

        c = torch.full((1, 36, 36, 3), 0.25)
        base = torch.ones_like(c)
        z = torch.zeros_like(c[..., :1])
        torch.testing.assert_close(screen_fill(c, z, z, base), base)
        torch.testing.assert_close(screen_fill(c, z, z + 1, base), c)
