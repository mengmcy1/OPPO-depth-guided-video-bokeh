"""Where a lens focuses on a subject that has depth of its own."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from src.ff_focus import Focus, Follow, in_focus
from src.ff_video_subjects import grown, placed

H, W = 80, 160


def scene(left=20, tilt=0.3):
    """A subject 120 pixels wide whose right side is nearer by 2 * tilt than its left side."""
    alpha, depth = torch.zeros(1, 1, H, W), torch.full((1, 2, H, W), 0.0)
    depth[:, 0] = 1.0
    x = torch.linspace(-1, 1, 120)
    right = min(W, left + 120)
    alpha[..., 10:-10, left:right] = 1.0
    depth[:, 0, 10:-10, left:right] = 1 + tilt * x[: right - left]
    distance = torch.where(alpha > 0.5, 12.0, -10.0)
    return SimpleNamespace(d=depth, alpha=alpha), distance


def flow(dx):
    """Everything moves dx pixels to the right: field to the frame before, and from there to here."""
    still = torch.zeros(H, W, 2, dtype=torch.float64)
    step = still + torch.tensor([float(dx), 0.0], dtype=torch.float64)
    return -step, step


class Chosen(unittest.TestCase):
    def test_near_part_without_a_point(self):
        focus = Focus()
        for _ in range(4):
            focus.observe(*scene())
        self.assertTrue(all(0.15 < focus.at(j) - 1 < 0.3 for j in range(4)))

    def test_flat_subject_is_focused_where_it_is(self):
        for point in (None, (40, 40)):
            focus = Focus(point)
            focus.observe(*scene(tilt=0.0))
            self.assertAlmostEqual(focus.at(0), 1.0, places=5)

    def test_clicked_part_is_sharp_whatever_its_depth(self):
        for x in (30, 80, 130):
            focus = Focus((x, 40))
            s, distance = scene()
            focus.observe(s, distance)
            self.assertAlmostEqual(focus.at(0), float(s.d[0, 0, 40, x]), delta=0.01)

    def test_focus_follows_the_part_not_the_place(self):
        focus = Focus((40, 40), spread=1.0)
        for j in range(8):
            focus.observe(*scene(left=20 + 3 * j), flow(3) if j else None)
        self.assertAlmostEqual(focus.found[-1], focus.found[0], delta=0.01)
        self.assertAlmostEqual(float(focus.follow.centre[0]), 61.0, delta=1.5)

    def test_hidden_part_keeps_the_focus_and_is_found_again(self):
        focus = Focus((40, 40))
        for j in range(9):
            s, distance = scene()
            if 3 <= j < 6:
                s.alpha[..., :100] = 0.0
            focus.observe(s, distance, flow(0) if j else None)
        self.assertEqual(len(set(focus.found[2:6])), 1)
        self.assertAlmostEqual(focus.found[-1], focus.found[0], delta=0.02)

    def test_part_that_flow_takes_to_the_scenery_returns_to_the_subject(self):
        focus = Focus((24, 40))
        for j in range(4):
            focus.observe(*scene(), flow(-15) if j else None)
        self.assertTrue(20 <= float(focus.follow.centre[0]) <= 32)
        self.assertAlmostEqual(focus.found[-1], focus.found[0], delta=0.03)

    def test_uncertain_frames_after_the_click_leave_the_clicked_frame_alone(self):
        focus = Focus((24, 40))
        for j in range(8):
            s, distance = scene()
            if j:
                s.d[:, 0] += 0.4  # the place where a lost part comes down is much nearer
            focus.observe(s, distance, flow(-15 if j < 6 else 0) if j else None)
        self.assertEqual([round(w, 1) for w in focus.weight[:6]], [4.0] + [0.3] * 5)
        self.assertEqual(focus.weight[-1], 1.0)
        self.assertLess(abs(focus.at(0) - focus.found[0]), 0.07)
        self.assertLess(abs(focus.at(7) - focus.found[7]), 0.02)

    def test_click_beside_the_subject_takes_its_nearest_part(self):
        focus = Focus((12, 40))
        s, distance = scene()
        focus.observe(s, distance)
        self.assertAlmostEqual(focus.at(0), float(s.d[0, 0, 40, 22]), delta=0.02)

    def test_subject_that_vanishes_leaves_a_finite_focus(self):
        for point in (None, (150, 5)):
            focus = Focus(point)
            for j in range(3):
                s, distance = scene()
                s.alpha[:] = 0.0
                focus.observe(s, distance, flow(400) if j else None)
            self.assertEqual(focus.found, [1.0] * 3)


class Waiting(unittest.TestCase):
    def test_every_scene_once_in_order_with_the_focus_of_the_whole_window(self):
        for count in (1, 5, 30):
            focus, seen = Focus(spread=2.0), []

            def scenes():
                for j in range(count):
                    seen.append(j)
                    focus.found.append(1 + 0.01 * j)
                    focus.weight.append(1.0)
                    yield j, f"scene {j}"

            out = []
            for row in in_focus(scenes(), focus, lambda: seen[-1]):
                self.assertLessEqual(len(seen) - row[0], focus.ahead + 1)
                out.append(row)
            self.assertEqual([r[:3] for r in out], [(j, f"scene {j}", j) for j in range(count)])
            for j, *_, value in out:
                self.assertAlmostEqual(value, focus.at(j), places=12)

    def test_follow_starts_inside_the_picture(self):
        cloud = Follow((W + 50, -20)).step(torch.ones(1, H, W))
        self.assertTrue(bool(((cloud >= 0) & (cloud <= torch.tensor([W - 1, H - 1]))).all()) and len(cloud) > 0)


class Placed(unittest.TestCase):
    def test_same_part_of_the_video_whatever_its_shape(self):
        for w, h in ((1280, 720), (960, 720), (405, 720), (1280, 540)):
            roi = ((1280 - w) // 2, (720 - h) // 2, w, h)
            for u, v in ((0, 0), (0.2, 0.5), (1, 1)):
                x, y = placed((u, v), roi)
                self.assertAlmostEqual((x - roi[0]) / (w - 1), u, delta=0.5 / (w - 1) + 1e-9)
                self.assertAlmostEqual((y - roi[1]) / (h - 1), v, delta=0.5 / (h - 1) + 1e-9)
        for bad in ((-0.1, 0.5), (0.5, 1.2), (float("nan"), 0.5)):
            with self.assertRaises(ValueError):
                placed(bad, (0, 0, 1280, 720))


class Joined(unittest.TestCase):
    """A click beside the subject makes it larger only by what goes with it."""

    def setUp(self):
        self.bike, self.rider, self.tree = (np.zeros((60, 100), bool) for _ in range(3))
        self.bike[30:50, 40:70] = self.rider[10:32, 50:60] = self.tree[5:50, 72:90] = True
        self.q = np.full((60, 100), 40, "u1")
        self.q[self.bike], self.q[self.rider], self.q[self.tree] = 200, 190, 60

    def test_rider_joins_the_bike(self):
        self.assertTrue(grown(self.bike, self.bike | self.rider, self.q))

    def test_scenery_and_another_choice_do_not(self):
        self.assertFalse(grown(self.bike, self.bike | self.tree, self.q))
        self.assertFalse(grown(self.bike, self.rider, self.q))
        self.assertFalse(grown(self.bike, self.bike, self.q))
        far = np.zeros_like(self.bike)
        far[:5, :10] = True
        self.assertFalse(grown(self.bike, self.bike | far, np.where(far, 200, self.q).astype("u1")))


if __name__ == "__main__":
    unittest.main()
