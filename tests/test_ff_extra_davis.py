"""Small CPU checks for DAVIS selection, control-free scoring and blur diagnostics."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from route3_ff_query.extra_error_budget import account
from route3_ff_query.extra_radius import bank, equivalent, sample_psf, zones
from route3_ff_query.extra_rescue import islands, seeds
from route3_ff_query.subject_instance_score import compute
from route3_ff_query.subject_objects import correlation

from src.ff_motion import byte, linear, srgb


class ExtraMovie(unittest.TestCase):
    def test_normalizations_are_global_and_bins_exact(self):
        rng = np.random.default_rng(123)
        x, y, z = rng.normal(size=(3, 32, 48))
        mask, track, one = rng.random(size=(3, 32, 48)) > 0.3
        radius = rng.uniform(0, 6, x.shape)
        c = account(x, {"base": y, "atb": z}, mask, one, track, radius)
        self.assertEqual(c["count"].sum(), mask.sum())
        self.assertAlmostEqual(
            (c["atb"] - c["base"]).sum(), correlation(x, y, mask) - correlation(x, z, mask), places=12
        )
        self.assertAlmostEqual(c["base"].sum(), 1.0 - correlation(x, y, mask), places=12)
        self.assertEqual(
            int(c["count"].reshape(2, 2, 3)[1, 0, 2]), int((mask & track & ~one & (radius > 3.0)).sum())
        )

    def test_thresholds_and_flat_inputs(self):
        q = np.array([[0.2, 1.0, 2.0, 3.0, 4.0]])
        ok = np.ones_like(q, dtype=bool)
        out = account(q, {"base": q}, ok, ok, ok, q)
        self.assertEqual(out["base"].sum(), 0)
        self.assertEqual(out["count"][:3].tolist(), [2, 2, 1])
        with self.assertRaises(ValueError):
            account(q, {"base": np.ones_like(q)}, ok, ok, ok, q)

    def test_interior_uses_no_outputs(self):
        x = np.zeros((96, 120, 3), dtype="uint8")
        x[::2] = 255
        signed = np.zeros(x.shape[:2], dtype="f")
        label = signed == 0
        a, _ = zones(x, signed, label, label)
        self.assertTrue(a["tracked"].any())
        self.assertFalse(a["exterior"].any())
        signed[::2] = 4.0
        b, _ = zones(x, signed, label, label)
        self.assertFalse(b["tracked"].any())

    def test_apparent_radius_with_an_independent_sampling_rule(self):
        rgb = np.random.default_rng(6).integers(0, 256, (120, 144, 3), dtype=np.uint8)
        templates = bank(rgb)
        for r in (0.0, 2.5, 7.0, 14.0):
            im = byte(srgb(cv2.filter2D(linear(rgb.astype("f") / 255.0), -1, sample_psf(r))))
            self.assertLessEqual(abs(float(np.median(equivalent(templates, im)["radius"])) - r), 0.5)

    def test_enclosed_regions_preserve_border_and_reject_outliers(self):
        q = np.ones((100, 140), bool)
        q[:40, 10:66] = False
        q[54:92, 50:90] = False
        q[63:65, 97:99] = False
        selected, _, indices = islands(q)
        self.assertEqual(len(indices), 1)
        self.assertEqual(selected.sum(), 38 * 40)
        for x, y in seeds(q):
            self.assertTrue(selected[y, x])
        self.assertEqual(seeds(np.zeros_like(q)), [])
        self.assertEqual(seeds(np.ones_like(q)), [])

    def test_best_id_is_fixed_across_frames_and_void_is_excluded(self):
        q = np.array([[1, 1, 0, 255], [0, 0, 2, 255]], "uint8")
        # Use the actual scoring grid to avoid making ID accounting depend
        # on a 288-fold enlargement of a two-row artificial image.
        q = q.repeat(288, axis=0).repeat(256, axis=1)
        m = np.stack([(q == i) | (q == 255) for i in (1, 2)])
        with TemporaryDirectory() as folder:
            src = Path(folder) / "test.png"
            Image.fromarray(q).save(src)
            scores = compute({"linked": m}, [src, src])
        self.assertEqual(scores["identities"], 2)
        x = scores["scores"]["linked"]
        self.assertEqual(x["best_id"], 1)
        self.assertAlmostEqual(x["instance_iou"], 0.4)
        self.assertAlmostEqual(x["pixel_iou"], 0.5)
        self.assertAlmostEqual(x["labeled_fraction"], 1.0)
