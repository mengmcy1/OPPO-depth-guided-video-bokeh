"""Regression tests for shutter factorization, visibility and accelerated controls."""

import unittest

import cv2
import numpy as np
import torch

from src.ff_alpha import CoverageNet, distance, predict
from src.ff_defocus import DefocusHead, basis, guarded, projected
from src.ff_lens_controls import (
    backed,
    fused_extension,
    gaussian,
    predict_coverage,
    silhouette,
)
from src.ff_matte import estimate_silhouette
from src.ff_motion import screened
from src.ff_plate_optics import camera_lens, donor_band, joint_lens
from src.ff_pupil import step_backing
from src.ff_rear import RearField, control
from src.ff_shutter import (
    ShutterPlate,
    background_radius,
    feasible,
    interior_radius,
    layer_change,
    layer_mix,
    local_evidence,
)
from src.ff_subject import choose


class Layers(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.rgb = torch.rand(1, 3, 39, 59)
        self.map = torch.ones_like(self.rgb[:, :1])

    def test_linear_recomposition(self):
        a = torch.rand_like(self.map)
        a[..., ::4] = 1
        a[..., 2::4] = 0
        bg, pm = feasible(self.rgb, torch.rand_like(self.rgb), a)
        torch.testing.assert_close(pm + (1 - a) * bg, self.rgb, atol=2.0e-7, rtol=0)
        self.assertTrue((pm <= a + 2.0e-7).all() and (pm >= -1.0e-7).all())
        self.assertTrue((bg >= 0).all() and (bg <= 1).all())
        self.assertTrue(torch.equal(layer_change(self.rgb, bg, a, bg), self.rgb))
        self.assertTrue(torch.equal(layer_change(self.rgb, bg, self.map, 1 - bg), self.rgb))

    def test_pupil_and_moving_foreground(self):
        # Constant plates have no optical change. A centre sample is exact.
        bg = self.rgb * 0 + 0.4
        out, delta = camera_lens(bg, 3 * self.map, 12, foreground=(bg * 0.6, 0.6 * self.map, 2 * self.map))
        torch.testing.assert_close(out, bg)
        torch.testing.assert_close(delta, torch.zeros_like(bg))
        self.assertIs(camera_lens(self.rgb, self.map, 1), self.rgb)
        with torch.no_grad():
            # No residual centre blur, regardless of learned outputs.
            net = ShutterPlate().eval()
            for x in joint_lens(net, self.rgb, self.map, 0 * self.map, self.rgb, samples=16):
                self.assertTrue(torch.equal(x, self.rgb))

    def test_sign_support_ordering(self):
        d = (torch.arange(59) - 28).float()[None, None, None, :] * self.map
        r = torch.where(d > 0, -3.0, -9.0)
        far = background_radius(r, d)
        front = interior_radius(r, d, far)
        self.assertLess(float(front[0, 0, 18, 28]), -2)
        self.assertTrue((front >= -far).all())
        self.assertTrue((far >= 0).all())
        self.assertLess(float(layer_mix(r, d, far)[0, 0, 12, 4]), 1.0e-6)
        self.assertGreater(float(layer_mix(r, d, far)[0, 0, 12, 28]), 0.99)
        r[..., 25] = 6
        self.assertEqual(float(layer_mix(r, d, far)[0, 0, 12, 28]), 0.0)
        motion, detail = local_evidence(self.rgb, d, d, d)
        self.assertEqual(int(torch.count_nonzero(motion)), 0)
        self.assertTrue((detail >= 0).all() and (detail <= 1).all())

    def test_stationary_detail_and_identity(self):
        x = torch.rand((1, 17, 39, 59))
        x[:, 12] = 0
        x[:, 13:16] = 0
        model = DefocusHead("weights").eval()
        self.assertEqual(len(list(basis(x))), 12)
        self.assertTrue(torch.equal(model(x), x[:, 3:6]))
        x[:, 13:16] = 7
        x[:, 12] = 18
        base = x[:, 3:6]
        self.assertTrue(torch.equal(model(x), base))
        self.assertTrue(torch.equal(guarded(x, self.rgb, variant="low"), base))

    def test_third_layer_stays_ordered(self):
        plate = self.rgb * 0.6
        a = 0.6 * self.map
        d = (torch.arange(59) - 30).float()[None, None, None, :] * self.map
        r0 = 6 * self.map
        with torch.no_grad():
            pred = RearField().eval()(self.rgb, d, -r0, a, plate, r0)
            for hard in (False, True):
                near, far, bg, confidence = control(pred, plate, r0, hard=hard)
                self.assertTrue((near <= far).all() and (near >= 0).all())
                self.assertTrue((bg >= 0).all() and (bg <= 1).all())
                self.assertTrue((confidence >= 0).all() and (confidence <= 1).all())
        zero = joint_lens(
            ShutterPlate(), self.rgb, d, torch.zeros_like(d), self.rgb, samples=10, rear_field=RearField()
        )
        for v in zero:
            torch.testing.assert_close(v, self.rgb)

    def test_active_donors_with_non_square_intrinsics(self):
        k = torch.tensor([[40.0, 0.0, 29.0], [0.0, 60.0, 19.0], [0.0, 0.0, 1.0]])
        trust = torch.zeros_like(self.map)
        trust[:, :, 19, 29] = 0.4
        donors = donor_band(trust, 5 * self.map, k, 0.01, 0.5)
        self.assertTrue(donors[10:29, 20:39].all())
        self.assertFalse(donors[0, 0])
        k[0, 1] = 1.0
        self.assertIsNone(donor_band(trust, 5 * self.map, k, 0.01, 0.5))

    def test_projected_update_matches_stencil(self):
        d = (torch.arange(59) - 28).float()[None, None, None, :] * self.map

        def hwc(x):
            return x[0].permute(1, 2, 0).numpy()

        a = screened(hwc(self.rgb), hwc(1 - self.rgb), d[0, 0].numpy())
        b = hwc(projected(self.rgb, 1 - self.rgb, d))
        np.testing.assert_allclose(b, a, atol=3.0e-6, rtol=0)


class CameraControls(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.array = rng.random((64, 84, 3), dtype=np.float32)
        self.mask = np.zeros((64, 84), bool)
        self.mask[10:52, 6:39] = True
        self.d = distance(self.mask)
        self.z = np.where(self.mask, 1.0, 2.0).astype("f")

    def test_blur_and_silhouette(self):
        x = torch.from_numpy(self.array)
        for sig in (1.0, 2.0, 2.5, 9.0):
            ref = cv2.GaussianBlur(self.array, (0, 0), sig, borderType=cv2.BORDER_REPLICATE)
            y = gaussian(x.permute(2, 0, 1), sig).permute(1, 2, 0).numpy()
            np.testing.assert_allclose(y, ref, atol=2.0e-6, rtol=0)
        # Compare analytic donors across both colourful and smooth areas.
        a = self.array * 0.25 + 0.65 * self.mask[..., None].astype("f")
        old = estimate_silhouette(a, self.mask, self.z, 1.0, 1.0, 19.0, 0.5)
        new = silhouette(torch.from_numpy(a), torch.from_numpy(self.z), torch.from_numpy(self.d), 1.0, 19.0)
        for key in old.__dataclass_fields__:
            np.testing.assert_allclose(getattr(old, key), getattr(new, key).numpy(), rtol=0, atol=1.0e-4)

    def test_backing_near_step(self):
        z = self.z.copy()
        z[:, 59:] = 4
        z[:, 59] = 3
        data = {"z": z, "z2": z * 1.1, "rear": self.array, "tears": np.zeros((4, *z.shape), bool)}
        raw, reference, _ = step_backing(self.array, data, self.mask, 1.0, 22.0, resolve=True)
        f = {k: torch.from_numpy(v) if k != "z" else v for k, v in data.items()}
        f["distance"] = torch.from_numpy(self.d)
        y, pred, _ = backed(torch.from_numpy(self.array), f, self.mask, 1.0, 22.0, resolve=True)
        np.testing.assert_allclose(y.numpy(), raw, atol=2.0e-5)
        for key in ["z", "z2", "rear", "tears"]:
            np.testing.assert_allclose(pred[key].numpy(), reference[key], atol=2.0e-5)

    def test_coverage_border_and_donors(self):
        torch.manual_seed(91)
        net = CoverageNet().eval()
        image = (self.array * 255).astype("uint8")
        ref = predict(net, image, self.mask)
        raw = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255
        sd = torch.from_numpy(self.d)
        with torch.no_grad():
            out = predict_coverage(net, raw, sd[None, None])
        np.testing.assert_allclose(out[0, 0].numpy(), ref, atol=2.0e-6)
        z = torch.from_numpy(self.z)
        fg = torch.from_numpy(self.array)
        z2, back = fused_extension(fg, z, z * 1.1, fg, sd, 1.0, 7)
        self.assertTrue(torch.equal(back[sd < 0], fg[sd < 0]))
        self.assertTrue(torch.equal(z2[sd < 0], (z * 1.1)[sd < 0]))
        self.assertTrue(torch.all(z2 >= z))

    def test_whole_subject_is_opt_in(self):
        m = np.zeros((3, 40, 40), bool)
        m[0, 20:22, 20:22] = True
        m[1, 10:32, 8:24] = True
        m[2] = True
        q = np.array([0.85, 0.03, 0.02])
        self.assertEqual(choose(m, q, (0.5, 0.5))[0], 0)
        self.assertEqual(choose(m, q, (0.5, 0.5), whole=True)[0], 1)
        m[0, 14:26, 14:26] = True
        self.assertEqual(choose(m, q, (0.5, 0.5), whole=True)[0], 0)


if __name__ == "__main__":
    unittest.main()
