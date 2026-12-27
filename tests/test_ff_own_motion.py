"""Relief from motion carried through a clip."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

import src.ff_own_motion as own

H, W = 64, 96


class Parts(unittest.TestCase):
    def test_no_frame_is_far_from_a_key_frame(self):
        for count in (5, 6, 24, 25, 26, 27, 48, 100):
            for every in (1, 2, 4, 6):
                keys = own.key_frames(count, every)
                self.assertEqual(keys, sorted(set(keys)))
                self.assertLess(keys[-1], count)
                self.assertLessEqual(max(min(abs(j - k) for k in keys) for j in range(count)), max(1, every // 2 + every % 2))

    def test_ratio_is_steady_and_what_stands_before_the_subject_does_not_count(self):
        inverse = np.full((9, 30, 30), 0.5)
        masks = np.zeros((9, 30, 30), bool)
        masks[:, 6:18, 6:18] = True
        inverse[masks] = 2.0
        inverse[4][masks[4]] = 8.0  # one bad frame
        inverse[:, 20:] = 5.0  # road between the camera and the subject
        masks[7] = False
        inverse[7, 6:18, 6:18] = 5.0
        self.assertTrue(np.allclose(own.ratios(inverse, masks), 0.25))
        self.assertIsNone(own.ratios(inverse, np.zeros_like(masks)))
        self.assertIsNone(own.ratios(np.full_like(inverse, 0.5), masks))

    def test_same_zero_as_the_lens(self):
        from src.ff_rack import background_plane
        from src.ff_video_priors import focus_curve

        rng = np.random.default_rng(1)
        q = rng.integers(0, 180, (6, 60, 60), "u1")
        masks = np.zeros(q.shape, bool)
        masks[:, 20:40, 20:40] = True
        q[masks] = 150
        focus = focus_curve(q, masks)
        far = background_plane(q, focus, masks)[0]
        self.assertAlmostEqual(own.ratios(q.astype("f"), masks)[0], far * 255 / 150, delta=0.03)

    def test_weight_falls_where_depth_is_vague_and_where_a_part_moves_on_its_own(self):
        zone = torch.zeros(H, W, dtype=torch.bool)
        zone[10:-10, 10:-10] = True
        error, left = torch.full((H, W), 0.1), torch.full((H, W), 0.4)
        error[:, :30], left[:, 60:] = 2.0, 4.0
        w = own.local_weight(error, left, zone)
        self.assertGreater(float(w[30, 45]), 0.9)
        self.assertLess(float(w[30, 18]), 0.1)
        self.assertLess(float(w[30, 75]), 0.15)
        self.assertEqual(float(w[~zone].abs().max()), 0.0)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class Clip(unittest.TestCase):
    """A subject at rest in front of a camera at rest, whose key frames say 0.2 on the left and -0.2 on the right."""

    def setUp(self):
        self.rgb = np.random.default_rng(0).integers(0, 255, (13, H, W, 3), "u1")
        self.rgb[:] = self.rgb[:1]
        self.distance = torch.full((1, 1, H, W), -30.0, device="cuda")
        self.distance[..., 8:-8, 8:-8] = 12.0
        self.zone = self.distance[0, 0] > 3
        still = torch.zeros(1, 2, H, W, 2, device="cuda")
        patch = mock.patch.object(own, "raw_flow", lambda *a, **k: still)
        patch.start()
        self.addCleanup(patch.stop)
        self.relief = torch.full((1, 1, H, W), 0.05, device="cuda")

    def clip(self, passed, weight=1.0, **more):
        made = own.OwnMotion.__new__(own.OwnMotion)
        height = torch.where(torch.arange(W, device="cuda") < W // 2, 0.2, -0.2).expand(H, W) * self.zone
        made.rgb, made.raft, made.radius, made.every, made.reach, made.local = self.rgb, (None, None), 6.4, 4, 8, True
        made.uv, made.used, made.partial = own.pixels(H, W, "cuda"), True, False
        made.maps = {j: torch.stack([height, self.zone.float(), weight * self.zone.float()]) for j in passed}
        for k, v in more.items():
            setattr(made, k, v)
        return made

    def test_clip_that_failed_changes_nothing(self):
        self.assertIs(self.clip([2, 6], used=False)(4, self.relief, self.distance), self.relief)

    def test_frames_between_and_the_mean_stays(self):
        made = self.clip([2, 6, 10])
        for j in (2, 4, 5, 12):
            out = made(j, self.relief, self.distance)[0, 0]
            self.assertAlmostEqual(float(out[self.zone].mean()), 0.05, places=3)
            self.assertAlmostEqual(float(out[32, 20] - out[32, 76]), 0.4, delta=0.01)
            self.assertAlmostEqual(float(out[2, 2]), 0.05, places=5)

    def test_mask_that_holds_more_than_the_moving_thing_is_refused(self):
        def attempt(rgb, raft, j, single, distance, evidence):
            left = torch.where(torch.arange(W, device="cuda") < smoke, 6.0, 0.3).expand(H, W)
            found = torch.stack([single, torch.full_like(single, 0.005), left])
            return SimpleNamespace(shared=torch.zeros(2), gain=1.0), found, dict(frame=j, adopted=True)

        for smoke, used in ((0, True), (30, True), (70, False)):
            with mock.patch.object(own, "attempt", attempt), mock.patch.object(own, "Evidence", lambda *a: "flow"):
                made = own.OwnMotion(self.rgb, lambda j: (0 * self.distance[0, 0], self.distance[0, 0]), [0.4] * 13, None, 6.4)
            self.assertEqual(made.used, used, (smoke, made.rows[0]))

    def test_part_changes_nothing_outside_and_keeps_its_mean_depth(self):
        body = torch.zeros(H, W, device="cuda")
        body[12:-12, 20:60] = 1
        slope = 0.3 * torch.linspace(-1, 1, W, device="cuda").expand(H, W)
        made = self.clip([2, 6], partial=True)
        made.maps = {j: torch.stack([(slope + 0.5) * body, self.zone.float(), body]) for j in made.maps}
        out = made(4, self.relief, self.distance)[0, 0]
        self.assertAlmostEqual(float(out[body > 0].mean()), 0.05, places=3)
        self.assertGreater(float(out[32, 55] - out[32, 25]), 0.17)
        limbs = self.zone & (body == 0)
        self.assertTrue(torch.allclose(out[limbs], self.relief[0, 0][limbs], atol=1e-3))

    def test_steady_part_is_the_body_and_not_the_legs(self):
        zone, body = torch.zeros(2, 120, 200, dtype=torch.bool, device="cuda")
        body[20:70, 40:160] = True
        zone |= body
        for x in (45, 70, 120, 145):
            zone[70:110, x : x + 12] = True
        left = torch.where(body, 0.4, 5.0)
        part = own.steady_part(left, torch.ones_like(zone), zone)
        self.assertGreater(part[24:62, 44:156].mean(), 0.98)
        self.assertLess(part[82:].mean(), 0.01)
        self.assertIsNone(own.steady_part(0 * left + 9.0, torch.ones_like(zone), zone))

    def test_far_from_any_key_frame_the_old_relief_returns(self):
        made = self.clip([2])
        step = [float((v := made(j, self.relief, self.distance)[0, 0])[32, 20] - v[32, 76]) for j in (6, 8, 10, 12)]
        self.assertAlmostEqual(step[0], 0.4, delta=0.01)
        self.assertAlmostEqual(step[1], 0.2, delta=0.01)
        self.assertAlmostEqual(step[2], 0.0, delta=0.01)
        self.assertEqual(step[3], 0.0)

    def test_local_weight_can_be_switched_off(self):
        self.assertTrue(torch.allclose(self.clip([4], weight=0.0)(4, self.relief, self.distance), self.relief))
        out = self.clip([4], weight=0.0, local=False)(4, self.relief, self.distance)[0, 0]
        self.assertAlmostEqual(float(out[32, 20] - out[32, 76]), 0.4, delta=0.01)


if __name__ == "__main__":
    unittest.main()
