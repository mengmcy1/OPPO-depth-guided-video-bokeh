"""Controls for the paired metrics, lens and real-video review."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from route3_ff_query.edge_media import atb, locations, write_image
from route3_ff_query.edge_real import SNAP, matched_gap
from route3_ff_query.edge_report import FIELDS, contrast, timing
from route3_ff_query.motion_variants import PRIORS, read_frames, store_frames
from src.ff_video_io import dump


class EdgeReport(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_area_psnr_is_pooled_but_clips_are_equal_for_whole_image(self):
        def arm(value, n, e):
            metrics = {k: value for k in FIELDS}
            return dict(metrics, boundary=[n, e], visible=[n, e])

        rows = [
            {"arms": {"after": arm(39., 100, 1.), "before": arm(34., 100, 2.)}},
            {"arms": {"after": arm(31., 500, 16.), "before": arm(33., 500, 10.)}},
        ]
        score = contrast(rows, "after", "before")
        self.assertEqual(score["PSNR"]["left"], 35.)
        self.assertEqual(score["PSNR"]["delta"], 1.5)
        self.assertEqual(score["PSNR"]["counts"], [1, 1, 0])
        for region in ("boundary", "visible"):
            self.assertAlmostEqual(score[region]["delta"], 10*np.log10(12./17.))
        rows[1]["arms"]["before"]["boundary"][0] = 499
        with self.assertRaises(ValueError):
            contrast(rows, "after", "before")

    def test_lens_uses_one_target_and_requires_identical_track(self):
        for prior, delta in zip(PRIORS, [.5, .25], strict=True):
            dump(self.root / prior / "goat/ready.json",
                 dict(snapshot=SNAP, track="cluster", radius=20., focus=[delta+.2]*25, far=.2))
        self.assertAlmostEqual(matched_gap(self.root, "goat"), 5.)
        path = self.root / PRIORS[0] / "goat/ready.json"
        info = json.loads(path.read_text())
        path.write_text(json.dumps(dict(info, track="wrong")))
        with self.assertRaises(ValueError):
            matched_gap(self.root, "goat")

    def test_atb_hold_cannot_be_paired_with_a_different_focus(self):
        from types import SimpleNamespace

        d = self.root / "atb/dpL/blackswan"
        cfg = dict(clip="blackswan", frames=25, focus=[.62]*25, track="cluster", k=16)
        dump(d / "complete.json", dict(**cfg, camera="rgb-dpL", seed=0, w=4, overlap=2, decode=2,
                                       revision="f7a16959dd219080fb8eec0d32bb9602d8970c22"))
        image = np.full((576, 1024, 3), [24, 42, 108], np.uint8)
        self.assertTrue(cv2.imwrite(str(d/"00012.png"), image[:, :, ::-1]))
        opts = SimpleNamespace(real=self.root)
        np.testing.assert_array_equal(atb(opts, "dpL", "blackswan", 12, cfg), image)
        cfg["focus"][12] += .01
        with self.assertRaises(ValueError):
            atb(opts, "dpL", "blackswan", 12, cfg)

    def test_byte_deltas_and_lossless_crops_round_trip(self):
        rng = np.random.default_rng(55)
        frame = rng.integers(0, 256, size=(40, 64, 3), dtype=np.uint8)
        frames = {"off": frame, "before": 255-frame, "after": frame//2}
        path = self.root / "test.npz"
        store_frames(path, frames)
        check = read_frames(path)
        for tag, img in frames.items():
            np.testing.assert_array_equal(check[tag], img)
        png = self.root / "test.webp"
        write_image(png, frame)
        np.testing.assert_array_equal(cv2.imread(str(png))[:, :, ::-1], frame)
        mask = np.zeros((576, 1024), bool)
        mask[50:200, 444:522] = True
        masks = locations("blackswan", mask, 12)
        self.assertGreater(masks[0][1], masks[1][1])

    def test_timing_rejects_inconsistent_hardware(self):
        from route3_ff_query.davis import EXAMPLES

        for p in PRIORS:
            for arm in ("before", "after", "ATB"):
                for i, code in enumerate(EXAMPLES):
                    for r in range(2):
                        path = self.root / arm / f"{p}-{code}-{r}.json"
                        item = dict(prior=p, clip=code, arm=arm, repeat=r, frames=25, seconds=20+10*r,
                                    device=dict(index="2", name="GPU"), allocated=1, reserved=1.25,
                                    device_sample=2+i, checks=2, max_delta=0, mean_delta=0)
                        dump(path, item)
        block = timing(self.root)["priors"]["vda"]["before"]
        self.assertEqual(block["device_sample"], 5)
        self.assertEqual(block["fps"], 1.)
        item["device"]["index"] = "1"
        path.write_text(json.dumps(item))
        with self.assertRaises(ValueError):
            timing(self.root)


if __name__ == "__main__":
    unittest.main()
