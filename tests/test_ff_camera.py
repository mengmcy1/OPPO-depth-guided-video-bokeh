"""Coordinates on DA3, padded geometry and render grids."""

import unittest

import numpy as np
import torch

from src.ff_detail import crop_scale_intrinsics, window_intrinsics
from src.ovg_net import project


class WindowCamera(unittest.TestCase):
    def test_three_grids(self):
        native = np.array([[700.0, 0, 196], [0, 730, 196], [0, 0, 1]], "f")
        frames = np.stack([native] * 3)
        frames[-1, 0, 0] = 999
        original = frames.copy()
        calibrated = window_intrinsics(frames, (392, 392), (512, 512))
        self.assertEqual(calibrated.shape, (3, 3, 3))
        np.testing.assert_array_equal(original, frames)
        for intr in calibrated:
            np.testing.assert_allclose(intr, np.diag([512 / 392, 512 / 392, 1]) @ native, rtol=2e-7)
            lifted = crop_scale_intrinsics(intr, (0, 112, 512, 288), (1280, 720))
            np.testing.assert_allclose(lifted[:2, 2], [640, 360], atol=0.0001)
        raw = crop_scale_intrinsics(native, (0, 112, 512, 288), (1280, 720))
        np.testing.assert_array_equal(raw[:2, 2], [490, 210])

    def test_same_ray_and_relative_pose(self):
        native = np.array([[500.0, 0, 161.2], [0, 525.0, 128.6], [0, 0, 1]], "f")
        target = window_intrinsics(native[None], (266, 350), (480, 640))[0]
        xyz = torch.tensor([[0.1, 0.4, 2], [-0.1, 0.3, 2.5]], dtype=torch.float32)
        pose = torch.eye(4)
        neighbor = pose.clone()
        neighbor[:3, 3] = torch.tensor([0.04, 0.01, -0.04])
        reference, ok, _ = project(xyz, pose, neighbor, torch.from_numpy(native), (266, 350))
        current, both, _ = project(xyz, pose, neighbor, torch.from_numpy(target), (480, 640))
        torch.testing.assert_close(reference, current, rtol=0, atol=4e-7)
        self.assertTrue((ok & both).all())

    def test_sensor_override_and_no_double_scaling(self):
        k = np.eye(3, dtype="f")[None]
        np.testing.assert_array_equal(window_intrinsics(k, (512, 512), (512, 512)), k)
        out = window_intrinsics(k, (392, 392), (512, 512), fx=520.0)
        np.testing.assert_array_equal(out[0], [[520, 0, 256], [0, 520, 256], [0, 0, 1]])
        for shape in [None, (0, 512), (392,)]:
            with self.assertRaises(ValueError):
                window_intrinsics(k, shape, (512, 512))


class LensCoordinates(unittest.TestCase):
    def test_prescribed_radius_is_per_clip(self):
        from src.ff_disparity import background_gain

        q = np.array([[[2, 4, 180, 210, 0]], [[1, 55, 99, 200, 255]]], np.uint8)
        track = np.zeros_like(q, dtype=bool)
        track[0, 0, -1] = True
        focus = np.array([190.0, 100.0]) / 255.0
        gain = background_gain(q, focus, track, 20.0, 3.0)
        z = focus[:, None, None] - q.astype("d") / 255
        bg = z[(~track) & (z > 0)]
        self.assertEqual(gain["support"], len(bg))
        self.assertAlmostEqual(gain["gain"] * 20 * np.median(bg), 3.0)
        self.assertAlmostEqual(gain["applied_px"], 3.0)
        self.assertFalse(gain["limited"])
        # Odd-sized population and a clip with almost no defocus support.
        track[1, 0, 0] = True
        b = background_gain(q, focus, track, 20.0, 100.0)
        self.assertAlmostEqual(b["native_px"], 20 * np.median(z[(~track) & (z > 0)]))
        self.assertTrue(b["limited"])
        self.assertEqual(b["gain"], 2.0)
        with self.assertRaises(ValueError):
            background_gain(q, focus, np.ones_like(q, bool), 20.0, 5.0)
        for radius in [0.0, -1.0, float("nan")]:
            with self.assertRaises(ValueError):
                background_gain(q, focus, track, 20.0, radius)

    def test_virtual_camera(self):
        from src.ff_disparity import disparity_surfaces, local_layers

        rng = np.random.default_rng(17)
        q = rng.random((36, 64), dtype=np.float32)
        a = local_layers(rng.random((*q.shape, 3), dtype=np.float32))
        m = q > 0.94
        lens = a["K"][0, 0] * 0.025 / 1.4
        actual, zf = disparity_surfaces(a, q, 0.68, 18.0, lens, m)
        coc = lens * (1 / actual["z"] - 1 / zf)
        target = (q - 0.68) * 18.0
        target[m] = np.minimum(0.5, target[m])
        np.testing.assert_allclose(coc, target, rtol=0, atol=8.0e-6)
        np.testing.assert_array_equal(actual["z"], actual["z2"])

    def test_aperture_schedule(self):
        from src.ff_quadrature import disk_loss, nodes, pupil

        for n in (16, 32, 48, 64, 96):
            position = nodes(n)
            np.testing.assert_array_equal(position[: n // 2], -position[n // 2 :])
            self.assertLessEqual(np.linalg.norm(position, axis=1).max(), 1.0)
            self.assertLess(abs(np.square(position).sum(axis=1).mean() - 0.5), 0.025)
            value = disk_loss(position[: n // 2].astype("d").ravel())[0]
            self.assertLess(value, disk_loss(nodes(n, "golden")[: n // 2].astype("d").ravel())[0])
            closed = pupil(n, 0, device="cpu", dtype=torch.float32, scheme="disk")
            torch.testing.assert_close(closed, torch.zeros_like(closed))
        with self.assertRaises(ValueError):
            nodes(3)

    def test_energy_derivative(self):
        from src.ff_quadrature import disk_loss, paired_seed

        x = paired_seed(16).ravel()
        analytic = disk_loss(x)[1]
        probes = np.eye(len(x)) * 1.0e-5
        fd = np.array([(disk_loss(x + h)[0] - disk_loss(x - h)[0]) / 2.0e-5 for h in probes])
        np.testing.assert_allclose(analytic, fd, rtol=0, atol=1.0e-7)


class OccluderOptics(unittest.TestCase):
    def test_backing_only_where_pupil_can_reveal_focus(self):
        from src.ff_occluder import extend_focus

        # Focused object behind a wide foreground post and a distant wall.
        distance = torch.ones(15, 26) * 5
        distance[:, :4] = -3
        distance[:, 10:19] = -torch.tensor([1, 2, 3, 4, 5, 4, 3, 2, 1])
        z = torch.ones_like(distance)
        z[:, :4] = 2.0
        z[:, 10:19] = 0.5
        rgb = (distance > 0)[..., None].expand(-1, -1, 3).float()
        depth, back = extend_focus(rgb, z, z, rgb, distance, 1.0, 3.0)
        torch.testing.assert_close(depth[:, 10], torch.ones(15))
        torch.testing.assert_close(back[:, 10], torch.ones(15, 3))
        for i in (1, 6, 14, 21):
            torch.testing.assert_close(depth[:, i], z[:, i])
            torch.testing.assert_close(back[:, i], rgb[:, i])
        self.assertTrue((depth >= z).all())
        depth, back = extend_focus(rgb, z, z, rgb, distance, 1.0, 0.0)
        torch.testing.assert_close(depth, z, rtol=0, atol=0)
        torch.testing.assert_close(back, rgb, rtol=0, atol=0)

    def test_front_order_only(self):
        from src.ff_occluder import keep_optical, near_support

        d = torch.ones(1, 1, 19, 40)
        d[:, :, :, 10:18] = -1.0
        r = 5 * torch.ones_like(d)
        a = near_support(r, d)
        self.assertEqual(float(a[0, 0, 5, 11]), 1.0)
        self.assertEqual(float(a[0, 0, 5, 34]), 0.0)
        self.assertEqual(float(near_support(-r, d).max()), 0.0)
        self.assertEqual(float(near_support(r, d.abs()).max()), 0.0)
        z = torch.zeros(1, 3, 19, 40)
        y = keep_optical(z, z + 1, r, d)
        torch.testing.assert_close(y, a.expand_as(z))


class SensorFilter(unittest.TestCase):
    def test_variance_conservation_and_locality(self):
        from src.ff_pupil import filter_sensor, sensor_variance

        radius = torch.full((33, 33), -12.0)
        outside = torch.full_like(radius, -60.0)
        sensor = sensor_variance(radius, radius, outside, 32, 1.35)
        self.assertGreater(float(sensor.min()), 0.5)
        self.assertLessEqual(float(sensor.max()), 1.0)
        emitter = torch.zeros(33, 33, 3)
        emitter[16, 16] = 1.0
        filtered = filter_sensor(emitter, sensor)
        x = torch.arange(-16.0, 17.0)
        for axis in (0, 1):
            profile = filtered.sum(axis)[:, 0]
            self.assertAlmostEqual(float(profile.sum()), 1.0, places=6)
            self.assertAlmostEqual(float(profile @ x), 0.0, places=6)
            self.assertAlmostEqual(float(profile @ x.square()), float(sensor[0, 0]), places=6)
        for r, z, d in [
            (radius, radius, -outside),
            (radius, radius, outside * 0.3),
            (radius, radius - 2, outside),
            (radius * 0.01, radius * 0.01, outside),
            (-radius, -radius, outside),
        ]:
            w = sensor_variance(r, z, d, 32, 1.35)
            torch.testing.assert_close(filter_sensor(emitter, w), emitter, rtol=0, atol=0)
        radius[16, 14] = 0
        self.assertEqual(float(sensor_variance(radius, radius, outside, 32, 1.35)[16, 16]), 0.0)

    def test_pupil_identity(self):
        from src.ff_quadrature import pupil

        opts = dict(device="cpu", dtype=torch.float32)
        for n in (1, 32, 96):
            torch.testing.assert_close(
                pupil(n, 0.018, scheme="disk", **opts), pupil(n, 0.018, scheme="split", **opts), rtol=0, atol=0
            )


class SharedFocus(unittest.TestCase):
    def test_union_independent_ids_and_overlaps(self):
        from scripts.route3_ff_track import _track_union

        logits = torch.tensor([[[[-1.0, 1, 2, 0]]], [[[1.0, -1, 2, -2]]]])
        actual = _track_union(logits, [2, 1], 2)
        np.testing.assert_array_equal(actual, [[True, True, True, False]])
        self.assertEqual(actual.dtype, np.dtype(bool))
        np.testing.assert_array_equal(_track_union(logits[:1], [1], 1), (logits[0, 0] > 0).numpy())
        for ids, count in [([], 0), ([1], 2), ([1, 1], 2), ([1, 2, 1], 2), ([1, 2], 1)]:
            with self.assertRaises(ValueError):
                _track_union(logits, ids, count)

    def test_reject_new_prompts_on_cache_and_out_of_range(self):
        import io
        import os
        import sys
        from pathlib import Path
        from unittest.mock import patch

        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
            from scripts.route3_ff_motion_video import main
        cases = [
            (
                ["--source", "missing", "--point", "0", "1", "--focus-first"],
                "requires at least one --also-point",
            ),
            (["--reuse", "missing", "--also-point", ".5", ".5"], "original track"),
            (
                ["--source", "missing", "--point", "0", "1", "--also-point", "1.1", "1"],
                "normalized coordinates",
            ),
            (
                [
                    "--source",
                    "missing",
                    "--point",
                    "0",
                    "1",
                    "--also-point",
                    ".4",
                    ".5",
                    "--also-point",
                    "nan",
                    "0",
                ],
                "normalized coordinates",
            ),
        ]
        for args, msg in cases:
            with (
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
                patch.object(sys, "argv", ["test", "unused", *args]),
                patch.object(sys, "stderr", new_callable=io.StringIO) as err,
            ):
                with self.assertRaises(SystemExit) as raised:
                    main()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(msg, err.getvalue())

    def test_only_primary_sets_focus_through_absence(self):
        import io
        import sys
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        class Depth:
            @staticmethod
            def infer_video_depth(video, rate, **kwargs):
                return np.array([[[0, 255]], [[255, 255]], [[255, 255]]], dtype="f"), 1

        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        with patch.object(sys, "path", [scripts, *sys.path]), tempfile.TemporaryDirectory() as home:
            from scripts.route3_ff_motion.movie_inputs import estimate_depth

            root = Path(home)
            (root / "input").mkdir()
            masks = np.ones((3, 1, 2), bool)
            focus = np.zeros_like(masks)
            focus[[0, 2], 0, 0] = True
            np.savez(root / "track.npz", masks=masks, focus_masks=focus)
            estimate_depth(root, Depth(), "stub", 3, rgb_stream=io.BytesIO(bytes(18)))
            with np.load(root / "input/controls.npz") as z:
                np.testing.assert_array_equal(z["focus"], [0.0, 0.5, 1.0])
            masks[2, 0, 0] = False
            np.savez(root / "track.npz", masks=masks, focus_masks=focus)
            with self.assertRaisesRegex(ValueError, "subset"):
                estimate_depth(root, Depth(), "stub", 3, rgb_stream=io.BytesIO(bytes(18)))


class WorkingStorage(unittest.TestCase):
    def test_video_pipe_matches_stored_frames_and_rejects_truncation(self):
        import io
        import sys
        import tempfile
        from argparse import Namespace
        from pathlib import Path
        from unittest.mock import patch

        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        with patch.object(sys, "path", [scripts, *sys.path]), tempfile.TemporaryDirectory() as home:
            from scripts import route3_ff_motion_video as cli
            from scripts.route3_ff_motion.movie_inputs import estimate_depth

            # Use unequal channels and resize to catch a BGR/RGB swap.
            raw = np.random.default_rng(1).integers(256, size=(4, 360, 640, 3), dtype="uint8")
            base = Path(home)
            path = base / "source.mp4"
            path.touch()
            mask = np.ones((3, 288, 512), bool)
            decoded = []

            class Depth:
                @staticmethod
                def infer_video_depth(video, rate, **kwargs):
                    decoded.append(video)
                    return video[..., 0].astype("f"), 1

            def frames(source):
                self.assertEqual(source, path)
                for f in raw:
                    yield f, 23.0

            with patch.object(cli, "frames", frames):
                out = []
                for no_cache in (False, True):
                    root = base / str(no_cache)
                    root.mkdir()
                    opts = Namespace(
                        output=root,
                        video=path,
                        no_cache=no_cache,
                        limit=3,
                        fps=None,
                        long_side=512,
                        neighbor_background=False,
                    )
                    cli.prepare_local(opts)
                    self.assertEqual(cli.load(root)["reopen_video"], no_cache)
                    self.assertEqual(len(list((root / "input").glob("*.png"))), 0 if no_cache else 3)
                    np.savez_compressed(root / "track.npz", masks=mask)
                    pipeline = None
                    if no_cache:
                        pipeline = io.BytesIO()
                        for bgr in cli.video_images(path, 3, (512, 288)):
                            pipeline.write(np.ascontiguousarray(bgr[..., ::-1]))
                        pipeline.seek(0)
                    estimate_depth(root, Depth(), "stub", 3, rgb_stream=pipeline)
                    with np.load(root / "input/controls.npz") as z:
                        out.append((z["q"], z["focus"]))
                with self.assertRaisesRegex(ValueError, "RGB bytes"):
                    estimate_depth(root, Depth(), "stub", 3, rgb_stream=io.BytesIO(b"short"))
                with self.assertRaisesRegex(ValueError, "ended before"):
                    list(cli.video_images(path, 5, (512, 288)))
            np.testing.assert_array_equal(*decoded)
            for a, b in zip(*out, strict=True):
                np.testing.assert_array_equal(a, b)

    def test_transient_only_links_unchanged_pngs(self):
        import signal
        import sys
        import tempfile
        from argparse import Namespace
        from pathlib import Path
        from unittest.mock import patch

        import cv2

        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        with patch.object(sys, "path", [scripts, *sys.path]), tempfile.TemporaryDirectory() as home:
            from scripts.route3_ff_motion_video import prepare_local, transient_input

            base = Path(home)
            source = base / "source"
            source.mkdir()
            for i in range(3):
                im = np.full((288, 512, 3), i * 90, dtype=np.uint8)
                self.assertTrue(cv2.imwrite(str(source / f"{i:02}.png"), im))
            original = signal.getsignal(signal.SIGTERM)
            if original != signal.SIG_DFL:
                self.skipTest("The host manages SIGTERM")
            with self.assertRaises(SystemExit) as stop:
                with transient_input(base) as root:
                    opts = Namespace(
                        output=root, video=source, no_cache=True, limit=None, fps=None, long_side=512
                    )
                    prepare_local(opts)
                    self.assertEqual(sum(p.is_symlink() for p in (root / "input").iterdir()), 3)
                    signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            self.assertEqual(stop.exception.code, 143)
            self.assertEqual(signal.getsignal(signal.SIGTERM), original)
            self.assertFalse(root.exists())
            self.assertEqual(len(list(source.glob("*.png"))), 3)
            opts.output = base / "standalone"
            opts.output.mkdir()
            opts.no_cache = False
            prepare_local(opts)
            self.assertFalse(any(p.is_symlink() for p in (opts.output / "input").iterdir()))

    def test_presets_and_original_defaults(self):
        import sys
        from argparse import Namespace
        from pathlib import Path
        from unittest.mock import patch

        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
            from scripts.route3_ff_motion_video import set_render_defaults

        def args(name, reuse=False):
            opt = Namespace(
                preset=name,
                version=None,
                r1=None,
                samples=None,
                pupil=None,
                geometry=None,
                gpu_controls=False,
                prune=False,
                reuse=reuse,
                defer_vda=False,
            )
            set_render_defaults(opt)
            return opt

        a = args(None)
        self.assertEqual((a.version, a.samples, a.pupil, a.geometry), ("A", 96, "legacy", None))
        self.assertFalse(a.gpu_controls or a.prune or a.defer_vda or a.active_windows or a.compact_splat)
        s = args("local32")
        self.assertEqual((s.version, s.samples, s.pupil, s.geometry), ("R3", 32, "split", "local"))
        self.assertTrue(s.gpu_controls and s.prune and s.defer_vda and s.active_windows and s.compact_splat)
        self.assertNotEqual(s.r1, a.r1)
        q = args("local96", True)
        self.assertEqual((q.version, q.samples, q.pupil, q.geometry), ("R3", 96, "legacy", "local"))
        self.assertEqual(s.r1, q.r1)
        self.assertFalse(q.defer_vda or q.active_windows)
        self.assertTrue(q.compact_splat)
