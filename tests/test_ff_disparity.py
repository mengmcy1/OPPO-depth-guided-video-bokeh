import unittest

import numpy as np

from src.ff_disparity import disparity_surfaces
from src.ff_occluder import near_consensus, temporal_near


class ApertureControlTest(unittest.TestCase):
    def test_signed_control_and_rear_order(self):
        q = np.linspace(0, 1, 16, dtype="f").reshape(4, 4)
        mask = np.zeros_like(q, dtype=bool)
        mask[:, 0] = True
        z = np.full_like(q, 2.0)
        tear = np.zeros((4, *z.shape), bool)
        fields = {"z": z, "z2": z * 1.8, "tears": tear}
        new, focus = disparity_surfaces(fields, q, 0.4, 25.0, 48.0, mask)
        ref = (q - 0.4) * 25
        ref[mask] = np.clip(ref[mask], -0.5, 0.5)
        np.testing.assert_allclose(48 * (1.0 / new["z"] - 1.0 / focus), ref, atol=1.0e-5)
        np.testing.assert_allclose(new["z2"] / new["z"], 1.8, atol=1.0e-6)
        self.assertTrue(np.all(new["z"] > 0))
        self.assertTrue(new["tears"][0, :, 0].all())
        self.assertFalse(tear.any())
        with self.assertRaises(ValueError):
            disparity_surfaces(fields, q * 2, 0.4, 25.0, 48.0, mask)
        without, _ = disparity_surfaces(fields, q, 0.4, 25.0, 48.0, mask, None)
        np.testing.assert_allclose(48 * (1.0 / without["z"] - 1.0 / focus), (q - 0.4) * 25, atol=1.0e-5)

    def test_temporal_consensus_requires_both_times(self):
        shape = (12, 12)
        mask = np.zeros(shape, bool)
        mask[:5] = True
        colour = np.full((*shape, 3), 128, "uint8")
        flow = np.zeros((*shape, 2), "f")
        z = np.full(shape, 2.0, "f")
        z[:, 0] = 7.0
        f = {"z": z, "z2": z + 0.1}

        def neighbour(r):
            return flow, colour, mask, np.full(shape, r, "f")

        for batch in ([], [neighbour(7)], [neighbour(7), neighbour(2.5)]):
            out, n = temporal_near(f, mask, colour, 4.0, 12.0, batch)
            self.assertIs(out, f)
            self.assertEqual(n, 0)
        out, n = temporal_near(f, mask, colour, 4.0, 12.0, [neighbour(7), neighbour(7)])
        self.assertEqual(n, 77)
        np.testing.assert_array_equal(out["z"][mask], z[mask])
        np.testing.assert_array_equal(out["z"][:, 0], z[:, 0])
        np.testing.assert_allclose(12 * (1.0 / out["z"][~mask & (z == 2.0)] - 0.25), 7.0, atol=1e-5)
        self.assertTrue(np.all(out["z2"] >= out["z"]))

    def test_flat_near_surface_keeps_subject_and_colours(self):
        z = np.full((65, 120), 3.0, "f")
        m = np.zeros_like(z, dtype=bool)
        m[:, 40:48] = True
        x = np.zeros((*z.shape, 3), dtype="uint8")
        f = {"z": z, "z2": z + 1}
        self.assertIs(near_consensus(f, m, x, 10.0, 20.0)[0], f)
        z[32, 44] = 2.0
        out, _ = near_consensus(f, m, x, 10.0, 20.0)
        np.testing.assert_array_equal(out["z"][m], z[m])


if __name__ == "__main__":
    unittest.main()
