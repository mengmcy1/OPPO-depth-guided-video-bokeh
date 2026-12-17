"""Tests on pupil observations and the restricted RGB mixture."""

import unittest

import torch

from src.ff_aperture_response import ApertureStats, Response, features, unpack


class ResponseTests(unittest.TestCase):
    def test_constant_and_split(self):
        g = torch.Generator().manual_seed(341)
        rgb = torch.rand((9, 8, 11, 3), generator=g)
        offsets = torch.rand((9, 2), generator=g) - 0.5
        together, parts = ApertureStats(), ApertureStats()
        together(rgb, offsets, 1)
        parts(rgb[:3], offsets[:3], 1)
        parts(rgb[3:], offsets[3:], 1)
        for a, b in zip(together.measured(), parts.measured(), strict=True):
            torch.testing.assert_close(a, b)
        a, b, sd = parts.measured()
        mix = parts.weight / parts.n
        torch.testing.assert_close(a * (1 - mix) + b * mix, rgb.mean(0))
        torch.testing.assert_close(sd, rgb.std(0, unbiased=False))

    def test_angular_extremes_and_closed(self):
        stats = ApertureStats()
        pair = torch.tensor([0.0, 1.0])[:, None, None, None].expand(2, 4, 4, 3)
        off = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
        stats(pair, off, 0.0)
        with self.assertRaises(ValueError):
            stats.measured()
        stats(pair, off, 1.0)
        a, b, sd = stats.measured()
        self.assertEqual(a.max().item(), 0.0)
        self.assertEqual(b.min().item(), 1.0)
        self.assertEqual(sd.min().item(), 0.5)
        solo = ApertureStats()
        solo(pair[1:], off[:1], 1.0)
        x, y, z = solo.measured()
        torch.testing.assert_close(x, y)
        self.assertEqual(z.max().item(), 0.0)

    def test_closed_and_away(self):
        net = Response()
        x = torch.rand((1, 17, 23, 26))
        last = torch.rand_like(x[:, :3])
        x[:, 12] = -4
        x[:, 13] = 0
        data = features(dict(adaptive=last), x, None)
        out, w, gate = net(data, details=True)
        torch.testing.assert_close(out, last, atol=0, rtol=0)
        self.assertEqual(gate.max().item(), 0.0)
        torch.testing.assert_close(w.sum(1), torch.ones_like(gate[:, 0]))
        data[:, 10] = 7
        data[:, 9] = 42
        torch.testing.assert_close(net(data), last, atol=0, rtol=0)
        data[:, 9] = -4
        out = net(data)
        choices = torch.stack(unpack(data, True)[0])
        self.assertTrue(torch.all(out >= choices.amin(0) - 1.0e-6))
        self.assertTrue(torch.all(out <= choices.amax(0) + 1.0e-6))

    def test_spatial_control_cannot_access_pupil(self):
        net = Response(angular=False)
        x = torch.rand(1, 20, 32, 32)
        with torch.no_grad():
            net.out.weight.normal_()
            x[:, 9] = -4
            x[:, 10] = 7
            v = net(x)
            x[:, 11:] = torch.rand_like(x[:, 11:])
            torch.testing.assert_close(net(x), v, rtol=0, atol=0)

    def test_response_configuration(self):
        import sys
        from argparse import Namespace
        from pathlib import Path
        from unittest.mock import patch

        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
            from scripts.route3_ff_motion_video import set_response
        opt = Namespace(
            rack_focus=None,
            geometry="local",
            version="R3",
            near_response=None,
            response_weights=None,
            f_number=float("inf"),
        )
        set_response(opt)
        opt.response_weights = Path("unused.pt")
        with self.assertRaises(ValueError):
            set_response(opt)
        opt.response_weights = None
        opt.near_response = "angular"
        opt.rack_focus = [1, 2]
        with self.assertRaises(ValueError):
            set_response(opt)
        opt.rack_focus = None
        set_response(opt)
        self.assertEqual(opt.response_weights.parts[-2:], ("angular", "net.pt"))
        opt.geometry = "da3"
        with self.assertRaises(ValueError):
            set_response(opt)

    def test_normalized_training_outputs(self):
        m = Response(normalize=True)
        x = torch.rand((2, 20, 16, 18))
        x[:, 9] = -3.0
        x[:, 10] = 5.0
        result, logits, gate, candidates = m(x, training_scores=True)
        result.mean().backward()
        self.assertEqual(len(candidates), 5)
        self.assertEqual(tuple(logits.shape), (2, 5, 16, 18))
        self.assertTrue(torch.isfinite(m.out.weight.grad).all())
        self.assertGreater(gate.sum(), 0)
        self.assertTrue(torch.equal(result, m(x)))
