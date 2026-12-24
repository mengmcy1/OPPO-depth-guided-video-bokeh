import unittest

import cv2
import numpy as np
import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_alpha import distance
from src.ff_background_match import exposure_match
from src.ff_motion_ownership import give_back, neighbours
from src.ff_optical_gs import Layers
from src.ff_outline_metrics import second_outline
from src.ff_rack_near import without_own_rim

H, W = 128, 160


def field(mask):
    return torch.as_tensor(distance(mask))[None, None].float()


def disc(x, y, r):
    m = np.zeros((H, W), "u1")
    cv2.circle(m, (x, y), r, 1, -1)
    return m > 0


def picture(mask, scenery, skin=(200, 150, 120)):
    out = scenery.copy()
    out[mask] = skin
    return out


class OwnRim(unittest.TestCase):
    def setUp(self):
        self.mask = disc(60, 64, 30)
        self.track = torch.as_tensor(self.mask)[None, None].float()

    def test_depth_spilled_over_the_outline_is_not_an_occluder(self):
        signed = torch.full((1, 1, H, W), -6.0)
        signed[field(self.mask) > -6] = 4.0
        result = without_own_rim(signed, self.track)
        self.assertLessEqual(float(result[self.track < 0.5].max()), 0)
        torch.testing.assert_close(result[self.track > 0.5], signed[self.track > 0.5])

    def test_nearer_object_in_contact_stays(self):
        signed = torch.full((1, 1, H, W), -6.0)
        signed[self.track > 0.5] = 1.0
        pole = torch.zeros_like(signed, dtype=torch.bool)
        pole[..., 84:104] = True
        pole &= self.track < 0.5
        signed[pole] = 5.0
        torch.testing.assert_close(without_own_rim(signed, self.track), signed)


    def test_trunk_at_nearly_the_same_depth_stays(self):
        signed = torch.full((1, 1, H, W), -6.0)
        mask = self.mask.copy()
        mask[:, 50:70] = False
        track = torch.as_tensor(mask)[None, None].float()
        signed[track > 0.5] = 2.5
        signed[..., 50:70] = 3.0
        torch.testing.assert_close(without_own_rim(signed, track), signed)


class SwallowedBackground(unittest.TestCase):
    """A dark object behind the subject's edge, taken into the mask."""

    def scene(self, seen_in=4, radius=30, colour=(25, 20, 20), beyond=6.0):
        scenery = np.full((H, W, 3), 0, "u1") + np.array([110, 130, 60], "u1")
        spot = disc(60 + radius - 2, 64, 3)
        scenery[spot] = colour
        mask = disc(60, 64, radius)
        shown = picture(mask & ~spot, scenery)
        ids, frames, masks, flow, bank = [1, 2, 3, 4], {}, {}, [], np.zeros((1, 8, 10, H, W), "f4")
        for i, k in enumerate(ids):
            # The subject has moved left, so its new place no longer covers the spot.
            shift = 8 * k
            masks[k] = disc(60 - shift, 64, radius)
            frames[k] = picture(masks[k], scenery)
            f = np.zeros((2, H, W, 2), "f4")
            f[0, ..., 0] = np.where(mask, -shift, 0)
            flow.append(f)
            if i < seen_in:
                bank[0, 2 * i : 2 * i + 2, :3] = scenery.transpose(2, 0, 1)
                bank[0, 2 * i : 2 * i + 2, 5] = 255
        alpha = torch.as_tensor(mask)[None, None].float()
        raw = srgb_to_linear(torch.as_tensor(shown).permute(2, 0, 1)[None].float() / 255)
        zero = torch.zeros(1, 2, H, W)
        layers = Layers(raw * alpha, raw.clone(), alpha, zero, torch.zeros(1, 12, H, W), zero)
        signed = torch.where(torch.as_tensor(mask)[None, None], torch.tensor(0.0), torch.tensor(-beyond))
        near = (*neighbours(frames, masks, ids, flow, device="cpu"), signed)
        return layers, field(mask), torch.as_tensor(bank), near, torch.as_tensor(spot & mask)[None, None]

    def test_returned_to_the_scenery(self):
        scene, dist, bank, near, spot = self.scene()
        result, edit = give_back(scene, dist, bank, *near)
        self.assertGreater(float((result.alpha[spot] < 0.05).float().mean()), 0.8)
        far = field(spot[0, 0].numpy()) < -4
        torch.testing.assert_close(result.alpha[far], scene.alpha[far])
        torch.testing.assert_close(result.pinhole(), scene.pinhole(), atol=1e-6, rtol=0)
        self.assertTrue(edit.any())

    def test_ordinary_scenery_in_a_corner_is_left_alone(self):
        scene, dist, bank, near, _ = self.scene(colour=(110, 130, 60))
        self.assertIs(give_back(scene, dist, bank, *near)[0], scene)

    def test_one_frame_is_not_enough(self):
        scene, dist, bank, near, _ = self.scene(seen_in=1)
        self.assertIs(give_back(scene, dist, bank, *near)[0], scene)

    def test_thin_parts_are_left_alone(self):
        scene, dist, bank, near, _ = self.scene(radius=7)
        self.assertIs(give_back(scene, dist, bank, *near)[0], scene)


    def test_things_in_front_are_not_scenery(self):
        scene, dist, bank, near, _ = self.scene(beyond=-1.4)
        self.assertIs(give_back(scene, dist, bank, *near)[0], scene)


class ExposureMatch(unittest.TestCase):
    def test_a_travelling_shadow_is_continued_and_agreement_is_left_alone(self):
        d = field(disc(80, 64, 24))
        road = torch.full((1, 3, H, W), 0.4)
        shaded = road.clone()
        shaded[..., :80] = 0.05
        visible = d < -2
        gain = exposure_match(shaded, road, visible)
        rim = (d > 0) & (d < 4)
        left, right = rim.clone(), rim.clone()
        left[..., 66:] = False
        right[..., :94] = False
        self.assertLess(float((road * gain)[left.expand(1, 3, H, W)].max()), 0.12)
        torch.testing.assert_close((road * gain)[right.expand(1, 3, H, W)], road[right.expand(1, 3, H, W)])
        torch.testing.assert_close(exposure_match(road * 1.1, road, visible), torch.ones_like(road))


class SecondOutline(unittest.TestCase):
    def test_only_a_ghost_absent_from_the_input_counts(self):
        mask = disc(70, 64, 36)
        d = field(mask)
        ramp = ((d + 6) / 12).clamp(0, 1)
        colour = lambda a: (0.2 * a + 0.8 * (1 - a)).expand(1, 3, H, W)
        clean = colour(ramp)
        ghost = colour(torch.where((d < -1) & (d > -4), torch.ones_like(ramp) * 0.9, ramp))
        self.assertEqual(second_outline(clean, clean, d)[0], 0)
        self.assertGreater(second_outline(ghost, clean, d)[0], 0.9)
        self.assertEqual(second_outline(ghost, ghost, d)[0], 0)


if __name__ == "__main__":
    unittest.main()
