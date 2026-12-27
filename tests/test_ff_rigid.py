"""Relief of a rigid subject from its own motion, on flow computed from known shapes and motions."""

import unittest

import torch

from src.ff_joint_motion import turn
from src.ff_rigid import adopted, depth, explained, left_over, scaled, solve

H, W, F, AWAY = 96, 160, 190.0, 0.8


def shape():
    """Distance to the outline and true depth of a bulging subject, mean 1."""
    y, x = torch.meshgrid(torch.arange(H) - (H - 1) / 2, torch.arange(W) - (W - 1) / 2, indexing="ij")
    distance = 34 - (x.square() / 2.2 + y.square()).sqrt()
    relief = 0.25 * torch.exp(-((x - 12) ** 2 + y**2) / 500) + 0.003 * x
    return distance, 1 + relief - relief[distance > 3].mean()


def flow(true, rotation, move, bend=0.0):
    y, x = torch.meshgrid(torch.arange(H) - (H - 1) / 2, torch.arange(W) - (W - 1) / 2, indexing="ij")
    p = torch.stack([x, y], -1).double()
    rays = torch.cat([p / F, torch.ones(H, W, 1).double()], -1)
    u = rays @ turn(torch.tensor([rotation], dtype=torch.float64))[0].T + (true.double() + AWAY)[..., None] * torch.tensor(move, dtype=torch.float64)
    return F * u[..., :2] / u[..., 2:] - p + bend * torch.sin(p / 9).flip(-1)


def clip(true, side=0.03, bend=False, noise=0.0):
    """Flow to eight frames. side is the step across, with the turn that keeps the subject in view."""
    torch.manual_seed(0)
    flows = {}
    for j in (4, 5, 6, 7, 9, 10, 11, 12):
        t = j - 8
        flows[j] = flow(true, [0.0, side * t * 1.8, 0.002 * t], [-side * t, 0.004 * t * (side > 0), 0.0], 0.8 * t * (-1) ** j if bend else 0.0)
        flows[j] = flows[j] + noise * torch.randn_like(flows[j])
    return flows, {j: torch.ones(H, W, dtype=torch.float64) for j in flows}


def errors(guess):
    distance, true = shape()
    flows, trust = clip(true, noise=0.05)
    r = solve(guess, flows, trust, distance, 8)
    found = depth(r, flows, trust, (guess - r.low) / r.gain, distance)[0]
    zone = distance > 3
    a, b = found[zone] - found[zone].mean(), true[zone] - true[zone].mean()
    return r, float(torch.corrcoef(torch.stack([a, b]))[0, 1])


class Relief(unittest.TestCase):
    def test_shape_comes_from_motion_even_if_the_guess_is_poor(self):
        distance, true = shape()
        x = torch.linspace(-1, 1, W).expand(H, W)
        guess = 1 + 0.3 * (true - 1) + 0.05 * torch.sin(9 * x)
        zone = distance > 3
        before = float(torch.corrcoef(torch.stack([guess[zone], true[zone]]))[0, 1])
        r, after = errors(guess)
        self.assertLess(before, 0.9)
        self.assertGreater(after, 0.98)
        self.assertLess(float(r.doubt.median()), 0.1)

    def test_frames_left_out_tell_a_true_relief_from_a_wrong_one(self):
        distance, true = shape()
        flows, trust = clip(true, noise=0.05)
        test = {j: flows[j] for j in (5, 10)}
        left = {n: sum(explained(v, test, trust, distance, 8).values()) / 2 for n, v in dict(true=true, flat=torch.ones(H, W), hollow=2 - true, wrong=true.flip(1)).items()}
        self.assertLess(left["true"], 0.3 * left["flat"])
        self.assertLess(left["true"], 0.3 * left["wrong"])
        # The reversed shape is a near solution of its own, so its sign has to come from elsewhere.
        self.assertLess(left["hollow"], left["flat"])

    def test_limbs_show_up_as_what_is_left_over(self):
        distance, true = shape()
        flows, trust = clip(true, noise=0.05)
        limb = (torch.arange(H)[:, None] > 62).expand(H, W)
        for j in flows:
            flows[j] = flows[j] + limb[..., None] * torch.tensor([3.0 * (-1) ** j, 1.0], dtype=torch.float64)
        left = left_over(true, flows, trust, distance, 8)
        inside = distance > 3
        self.assertLess(float(left[inside & ~limb].mean()), 0.4)
        self.assertGreater(float(left[inside & limb].mean()), 2.0)
        self.assertEqual(float(left[distance <= 0].abs().max()), 0.0)

    def test_no_parallax_is_reported_as_doubt(self):
        distance, true = shape()
        flows, trust = clip(true, side=0.0, noise=0.1)
        r = solve(true, flows, trust, distance, 8)
        self.assertGreater(float(r.doubt.median()), 0.2)

    def test_scale_comes_from_motion_and_the_distance_of_the_scenery(self):
        distance, true = shape()
        r, _ = errors(true)
        flows, trust = clip(true, noise=0.05)
        zone = distance > 3
        found = scaled(r, depth(r, flows, trust, (true - r.low) / r.gain, distance)[0], zone, AWAY / (1 + AWAY))
        gain = float(((found - 1)[zone] @ (true - 1)[zone]) / (true - 1)[zone].square().sum())
        self.assertAlmostEqual(gain, 1.0, delta=0.15)

    def test_only_a_clear_gain_on_new_frames_is_adopted(self):
        good = dict(plane=2.0, single=1.2, motion=0.4, doubt=0.05, match=0.9)
        self.assertTrue(adopted(**good))
        for change in (dict(motion=1.1), dict(plane=0.2, single=0.15, motion=0.1), dict(doubt=0.5), dict(match=-0.8), dict(plane=9.0, single=8.0, motion=4.0)):
            self.assertFalse(adopted(**(good | change)))

    def test_too_small_a_subject_gives_nothing(self):
        distance, true = shape()
        self.assertIsNone(solve(true, *clip(true), distance - 33, 8))


if __name__ == "__main__":
    unittest.main()
