"""Offline near calibration must not invent a detection or change central RGB."""

import unittest
from dataclasses import replace

import numpy as np
import torch

from src.ff_contact_distance import adjust, bounded_band, compression, evidence
from src.ff_optical_gs import Layers
from src.ff_switch_surface import Part, apply, calibrate, components, flanked, resolve


class NearGeometry(unittest.TestCase):
    @staticmethod
    def setup():
        h, w = 72, 104
        raw = np.random.default_rng(1223).integers(0, 256, (h, w, 3), dtype="uint8")
        a = np.zeros((h, w), "uint8")
        a[4:-4, 45:56] = 255
        signed = np.ones((h, w), "f")
        learned = signed * 6.0
        return raw, a, signed, learned

    def test_fixed_scene_does_not_change(self):
        x, a, z, y = self.setup()
        for masks in ([a] * 8, [None] * 8, [None] * 4 + [a] * 4):
            picks, _ = calibrate(np.stack([x] * 8), [z] * 8, masks, [y] * 8)
            self.assertFalse(any(picks))

    def test_two_flanks_and_same_surface(self):
        x, a, z, y = self.setup()
        flags = [None, a, a, a, a, None]
        choices, details = calibrate(np.stack([x] * 6), [z] * 6, flags, [y] * 6, area=True)
        self.assertEqual([bool(u) for u in choices], [False, True, True, True, True, False])
        self.assertEqual(details[0]["switches"], [0, 4])
        self.assertEqual(choices[2], {1: 1.0})
        d = [z * 8, z, z, z, z, z]
        picks, _ = calibrate(np.stack([x] * 6), d, flags, [y] * 6, area=True)
        self.assertFalse(any(picks))

    def test_avoid_merging_different_components_in_the_same_exposure(self):
        node = Part(1, np.empty((0, 2)), 1.0, 6.0)
        objects = [{1: node, 2: node}, {1: node}, {1: node}]
        links = [((0, 1), (1, 1)), ((0, 2), (1, 1)), ((1, 1), (2, 1))]
        switches = [((0, 1), 0), ((2, 1), 2)]
        selected, tracks = resolve(objects, links, switches)
        self.assertIn(1, selected[0])
        self.assertNotIn(2, selected[0])
        self.assertEqual(len(tracks), 2)
        self.assertFalse(any(resolve(objects, links, switches[:1])[0]))

    def scene(self):
        _, a, z, y = self.setup()
        t = torch.from_numpy(a).float() / 255.0
        planes = torch.ones(1, 2, *t.shape)
        rgb = torch.zeros(1, 3, *t.shape)
        gs = torch.ones(1, 12, *t.shape)
        return (
            Layers(
                rgb,
                rgb,
                planes[:, :1],
                planes,
                gs,
                planes,
                blocker=(torch.stack([t] * 4), 1.0 + 0.1 * torch.from_numpy(y)),
                blocker_axes=gs[0, :6],
            ),
            a,
            z,
            y,
        )

    def test_brief_requires_both_immediate_switches(self):
        valid = dict(track=[[3, 1], [4, 3]], switches=[2, 4], bias=4.0, guide=0.7)
        choices = flanked([valid], 8)
        self.assertEqual(choices[3:5], [{1: 0.7}, {3: 0.7}])
        for row in (
            dict(switches=[2]),
            dict(guide=-0.3),
            dict(bias=2.9),
            dict(track=[[3, 1], [5, 2]], switches=[2, 5]),
        ):
            self.assertFalse(any(flanked([{**valid, **row}], 8)))
        self.assertTrue(flanked([{**valid, "track": [[4, 1]], "switches": [3, 4]}], 8)[4])

    def test_only_depth_and_axial_parameter(self):
        scene, a, _, _ = self.scene()
        self.assertIs(apply(scene, {}, 10.0), scene)
        z = apply(scene, {"1": 1.0}, 10.0)
        self.assertIs(z.blocker[0], scene.blocker[0])
        self.assertIs(z.alpha, scene.alpha)
        self.assertIs(z.gs, scene.gs)
        self.assertTrue(torch.all(z.blocker[1][a > 0] == 1.1))
        self.assertTrue(torch.equal(z.blocker[1][a == 0], scene.blocker[1][a == 0]))
        self.assertTrue(torch.equal(z.blocker_axes[:-1], scene.blocker_axes[:-1]))
        self.assertTrue(torch.all(z.blocker_axes[-1][a > 0] < 1.0))
        with self.assertRaises(ValueError):
            apply(scene, {"4": 3.0}, 10.0)

    def test_nonnegative_order_and_constrained_width(self):
        x = torch.ones((6, 8, 8))
        y = bounded_band(x, torch.full((8, 8), 0.09))
        self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(0.025 * torch.exp(2.5 * y[5]), torch.full((8, 8), 0.03))
        floor = bounded_band(x, torch.zeros((8, 8)))
        self.assertTrue(torch.all((floor >= -1) & (floor <= 1)))
        self.assertEqual(compression(0.25), 0)
        self.assertEqual(compression(0.75), 1)

    def test_neighbor_checks_and_unavailable_data(self):
        x, a, z, y = self.setup()
        movie = np.stack([x] * 5)
        opacity = a.astype("f") / 255.0
        flow = np.zeros((2, *a.shape, 2), "f")
        guides = np.stack([z] * 5)
        mask = np.zeros_like(guides, dtype=bool)
        mask[:, 10:50, 20:44] = True
        anchors = np.ones(5, dtype="f")
        cc, stats = evidence(movie, guides, mask, anchors, 0, [1, 2], [flow] * 2, opacity)
        self.assertEqual(stats[1]["votes"], 2)
        self.assertEqual(stats[1]["consensus"], 1.0)
        cloud = self.scene()[0]
        final = adjust(cloud, cc, stats, 0.1)
        self.assertTrue(torch.all(final.blocker[1][a > 0] == 1.0))
        reverse = flow.copy()
        reverse[1, ..., 0] = 20.0
        _, bad = evidence(movie, guides, mask, anchors, 0, [1, 2], [flow, reverse], opacity)
        self.assertEqual(bad[1]["votes"], 1)
        self.assertIs(adjust(cloud, cc, bad, 0.1), cloud)
        empty = replace(cloud, blocker_axes=None)
        self.assertIs(adjust(empty, cc, stats, 1.0), empty)
        self.assertEqual(components(a, z, y)[1][1].guide, 1.0)
        with self.assertRaises(ValueError):
            evidence(movie, guides, mask, anchors, 0, [1, 1], [flow] * 2, opacity)
