import unittest
from unittest.mock import patch

import numpy as np

from src.ff_subject_vote import (
    confirm_movement,
    resolve,
    spans_frame,
    support_dice,
    vote,
)


class Selection(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((9, 60, 92), bool)
        self.a[:, 20:35, 5:24] = True
        self.b = np.zeros_like(self.a)
        self.b[:, 22:41, 53:87] = True
        self.rgb = np.zeros((*self.a.shape, 3), np.uint8)
        self.a0 = dict(previous=False, use_expanded=True)

    def test_empty_salience_cannot_change_decision(self):
        self.assertEqual(support_dice(np.ones((7, 11)), self.b[0]), 0)
        with patch("src.ff_subject_vote.object_cue", return_value=np.zeros((7, 11))):
            _, _, meta = resolve(self.rgb, self.a, self.b, [], [], lambda: None)
        self.assertFalse(meta["use_expanded"])

    def test_half_overlapping_expansion_never_needs_a_vote(self):
        encoder = lambda: self.fail("Unnecessary feature pass")
        m = self.b | self.a
        result, _, info = resolve(self.rgb, self.a, m, [], [], encoder)
        self.assertTrue(info["previous"])
        np.testing.assert_array_equal(result, m)
        declined = vote(self.rgb, self.a, self.b, [], [6], encoder)
        self.assertFalse(declined["use_expanded"])

    def test_background_is_a_veto_only_when_observable(self):
        with patch("src.ff_subject_vote.relative_motion", return_value=None):
            self.assertTrue(confirm_movement(self.rgb, self.a, self.b, self.a0, veto=True)["use_expanded"])
            self.assertFalse(confirm_movement(self.rgb, self.a, self.b, self.a0)["use_expanded"])
        still = dict(background=0.4, multiple=0.25)
        with patch("src.ff_subject_vote.relative_motion", return_value=still):
            self.assertFalse(confirm_movement(self.rgb, self.a, self.b, self.a0, veto=True)["use_expanded"])

    def test_frame_span_and_padding(self):
        wide = self.b.copy()
        wide[:5, 10:50, :] = True
        self.assertTrue(spans_frame(wide))
        self.assertFalse(spans_frame(wide[1:]))
        self.assertTrue(spans_frame(wide.transpose(0, 2, 1)))
        self.assertFalse(spans_frame(self.a))

    def test_original_click_bypasses_automatic_track_choice(self):
        from src.ff_video_subjects import select_point

        result = select_point(self.rgb, None, (4, 1, 80, 52), (0.5, 0.5), "linked")
        self.assertEqual(result, [44, 27])

    def test_border_veto_is_limited_to_a_disagreement(self):
        fields = dict(use_expanded=True, previous=False, reason="appearance")
        wide = np.ones_like(self.a)
        with (
            patch("src.ff_subject_vote.vote", return_value=fields),
            patch("src.ff_subject_vote.confirm_movement", return_value=fields.copy()),
        ):
            masks, _, state = resolve(self.rgb, self.a, wide, [], [], lambda: None)
        self.assertEqual(state["reason"], "border")
        np.testing.assert_array_equal(masks, self.a)
        same, _, keep = resolve(self.rgb, self.a, wide, [], [], lambda: None)
        self.assertTrue(keep["previous"])
        np.testing.assert_array_equal(same, wide)

    def test_automatic_linked_path_falls_back_if_one_proposal_is_empty(self):
        from src.ff_video_subjects import track_subject

        with (
            patch("src.ff_video_subjects.select_point", return_value=[[1, 2], [4, 5]]),
            patch("src.ff_video_subjects.sammodel", return_value=object()),
            patch(
                "src.ff_video_subjects.track",
                side_effect=[ValueError("No detected subject in any frame"), (self.a, [])],
            ),
        ):
            prompt, masks, missing, _ = track_subject(
                self.rgb,
                None,
                (0, 0, 92, 60),
                None,
                point=None,
                subject="linked",
                dino_repo=None,
                dino_checkpoint=None,
                sam_bundle=None,
                sam_checkpoint=None,
            )
        self.assertEqual(prompt, [1, 2])
        self.assertEqual(missing, [])
        np.testing.assert_array_equal(self.a, masks)


if __name__ == "__main__":
    unittest.main()
