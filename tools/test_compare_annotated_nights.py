"""Focused tests for overlap aggregation used by the offline diagnostic."""
import unittest

from compare_annotated_nights import summarize_frames


class WindowSummaryTest(unittest.TestCase):
    def test_disjoint_context_does_not_contribute(self):
        frames = [
            dict(start=0, end=100, scores=[1.]),
            dict(start=100, end=200, scores=[.2]),
        ]
        self.assertAlmostEqual(.2, summarize_frames(frames, 100, 200, 0))

    def test_overlap_weighted_mean_and_peak_match_production_formula(self):
        frames = [
            dict(start=0, end=100, scores=[.2]),
            dict(start=50, end=150, scores=[.8]),
        ]
        self.assertAlmostEqual(.7 * .5 + .3 * .8,
                               summarize_frames(frames, 0, 150, 0))

    def test_less_than_half_overlap_is_excluded(self):
        frames = [
            dict(start=0, end=100, scores=[1.]),
            dict(start=60, end=160, scores=[.2]),
        ]
        self.assertAlmostEqual(.2, summarize_frames(frames, 60, 160, 0))

    def test_empty_support_is_zero(self):
        self.assertEqual(0., summarize_frames([], 0, 100, 0))

    def test_short_body_uses_body_length_as_overlap_denominator(self):
        self.assertAlmostEqual(.8, summarize_frames(
            [dict(start=0, end=100, scores=[.8])], 40, 60, 0))


if __name__ == "__main__":
    unittest.main()
