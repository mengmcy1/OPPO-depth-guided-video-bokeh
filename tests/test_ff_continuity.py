"""Support eligibility must not invent additional colors or opacity."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.ff_continuity import Correspondence, associate, crossing, update
from src.ff_motion_cover import Estimate, proposal, supported


class ContinuityTest(unittest.TestCase):
    def setUp(self):
        self.empty = np.zeros((96, 140), bool)
        self.strip = self.empty.copy()
        self.strip[:, 48:52] = True
        self.link = Correspondence(np.arange(self.empty.size).reshape(self.empty.shape), ~self.empty)
        self.person = self.empty.copy()
        self.person[22:65, 23:70] = True
        self.person[self.strip] = False

    def test_seed_exit(self):
        m = self.strip
        zero = self.empty
        _, previous = update(m, m)
        self.assertFalse(update(zero, m, self.link, previous)[0].any())
        _, previous = update(m, m, self.link, previous)
        for i in range(4):
            given, previous = update(zero, m, self.link, previous, ttl=3)
            self.assertEqual(bool(given.any()), i < 3)
        _, previous = update(m, m)
        _, previous = update(m, m, self.link, previous)
        self.assertFalse(update(zero, zero, self.link, previous)[0].any())
        broken = Correspondence(self.link.index, zero)
        self.assertFalse(update(zero, m, broken, previous)[0].any())

    def test_verify_each_component(self):
        second = np.roll(self.strip, 38, axis=1)
        both = self.strip | second
        np.testing.assert_array_equal(crossing(both, self.person), self.strip)
        np.testing.assert_array_equal(crossing(both.T, self.person.T), self.strip.T)
        solid = self.person | self.strip
        self.assertFalse(crossing(both, solid).any())
        nearby = np.roll(self.person, 15, axis=1)
        self.assertFalse(crossing(self.strip, nearby).any())
        _, state = update(self.strip, self.strip)
        _, state = update(self.strip, self.strip, self.link, state)
        selected, _ = update(self.empty, both, self.link, state)
        np.testing.assert_array_equal(selected, self.strip)

    def test_support_stays_current(self):
        base = np.stack([self.empty, self.strip, self.strip, self.strip, self.empty, self.empty])
        wide = np.stack([self.strip] * 5 + [self.empty])
        frames = np.zeros((*base.shape, 3), np.uint8)
        with patch("src.ff_continuity.adjacent", return_value=(self.link, self.link)):
            early, both = associate(frames, base, wide, subject=np.stack([self.person] * len(base)))
            np.testing.assert_array_equal(early.any((1, 2)), [0, 1, 1, 1, 1, 0])
            np.testing.assert_array_equal(both.any((1, 2)), [1, 1, 1, 1, 1, 0])
            _, none = associate(frames, base, wide, subject=np.zeros_like(base))
            np.testing.assert_array_equal(none, base)

    def test_acceptance_only(self):
        alpha = torch.full((1, 1, *self.empty.shape), 0.731)
        lead = alpha.clone()
        pred = Estimate(alpha, lead, None, None, None, None)

        def fake(*_, **kwargs):
            return pred

        self.assertIsNone(proposal(fake, None, (), self.person, selected=self.empty))
        out = proposal(fake, None, (), self.person, selected=self.strip)
        torch.testing.assert_close(out[2], supported(pred, self.strip)[0])
        self.assertIs(out[3], lead)
        self.assertEqual(float(out[2].max()), float(alpha.max()))


if __name__ == "__main__":
    unittest.main()
