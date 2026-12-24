"""Only pixels that other frames show as background may lose their opacity completely."""

import unittest

import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_background_match import colour_distance, credible
from src.ff_exposure_query import ExposureQuery
from src.ff_optical_gs import Layers

SIZE = 48


def inputs(streak):
    """An arm on the left, grass elsewhere, and a half-opaque streak six pixels outside the mask."""
    x = torch.arange(SIZE).float().expand(SIZE, SIZE)[None, None]
    distance = 20 - x
    grass = torch.full((1, 3, SIZE, SIZE), 0.5)
    shown = torch.where(distance > 0, torch.tensor([0.8, 0.6, 0.5]).view(1, 3, 1, 1), grass)
    mark = (distance < -5) & (distance > -8)
    shown = torch.where(mark, torch.as_tensor(streak).view(1, 3, 1, 1), shown)
    raw = srgb_to_linear(shown)
    alpha = torch.where(mark, 0.5, (distance > 0).float())
    backing = srgb_to_linear(grass)
    d = torch.cat([torch.ones(1, 1, SIZE, SIZE), torch.zeros(1, 1, SIZE, SIZE)], 1)
    layer = Layers(fg=raw - (1 - alpha) * backing, bg=backing, alpha=alpha, d=d, gs=torch.zeros(1, 12, SIZE, SIZE), use=torch.zeros(1, 2, SIZE, SIZE))
    x = torch.cat([shown * 255, torch.full((1, 1, SIZE, SIZE), 100.0), 128 + 5 * distance.clamp(-24, 24)], 1).round().byte()
    bank = torch.zeros(1, 8, 10, SIZE, SIZE)
    bank[:, :, :3] = 0.5 * 255
    bank[:, :, 3:6] = 100
    return layer, x, bank, mark


class BackgroundMatchTest(unittest.TestCase):
    def test_distance_allows_a_small_shift_and_ignores_unobserved_places(self):
        bank = torch.zeros(1, 2, 6, 24, 24)
        bank[:, 0, 0, :, 12] = 255
        bank[:, 0, 5] = 1
        shown = torch.zeros(1, 3, 24, 24)
        shown[:, 0, :, 14] = 1
        d = colour_distance(shown, bank)[0, 0]
        self.assertLess(float(d[12, 14]), 1e-6)
        self.assertGreater(float(colour_distance(shown, bank, shift=1)[0, 0, 12, 14]), 0.9)
        bank[:, :, 5] = 0
        self.assertGreater(float(colour_distance(shown, bank).min()), 5)

    def test_unrelated_candidates_are_rejected_as_a_whole(self):
        x = torch.arange(96).float().expand(96, 96)[None, None]
        distance = (40 - x).clamp(-24, 24)
        shown = torch.rand(1, 3, 96, 96, generator=torch.Generator().manual_seed(0)) * 0.1 + 0.6
        bank = torch.zeros(1, 3, 6, 96, 96)
        bank[:, :, 5] = 1
        bank[:, 0, :3] = shown * 255
        bank[:, 1, :3] = 40
        bank[:, 2, :3] = torch.roll(shown, 2, -1) * 255
        self.assertEqual(credible(shown, bank, distance).flatten().tolist(), [1, 0, 1])
        self.assertEqual(credible(shown, bank, torch.full_like(distance, 24)).flatten().tolist(), [1, 1, 1])

    def test_clearing_needs_evidence(self):
        net = ExposureQuery().eval()
        net.add_clear()
        torch.nn.init.constant_(net.clear.bias, 2.0)
        with torch.no_grad():
            for streak, cleared in (([0.5, 0.5, 0.5], True), ([0.1, 0.1, 0.1], False)):
                layer, x, bank, mark = inputs(streak)
                plain = ExposureQuery().eval()
                plain.load_state_dict({k: v for k, v in net.state_dict().items() if not k.startswith("clear")})
                new, old = net(layer, x, bank)[0], plain(layer, x, bank)[0]
                if cleared:
                    self.assertLess(float(new.alpha[mark].max()), 0.6 * float(old.alpha[mark].min()))
                else:
                    self.assertTrue(torch.allclose(new.alpha[mark], old.alpha[mark], atol=1e-4))
                before = layer.fg + (1 - layer.alpha) * layer.bg
                self.assertLess(float((new.fg + (1 - new.alpha) * new.bg - before).abs().max()), 1e-5)

    def test_both_generations_of_weights_load(self):
        old = ExposureQuery()
        fresh = ExposureQuery()
        fresh.load_state_dict(old.state_dict(), strict=True)
        self.assertIsNone(fresh.clear)
        old.add_clear()
        fresh = ExposureQuery()
        fresh.load_state_dict(old.state_dict(), strict=True)
        self.assertIsNotNone(fresh.clear)


if __name__ == "__main__":
    unittest.main()
