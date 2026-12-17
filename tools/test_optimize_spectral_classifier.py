import unittest

import numpy as np
from sklearn.dummy import DummyClassifier

from optimize_spectral_classifier import evaluate, metrics, night_folds, FEATURE_SETS
from optimize_spectral_classifier import candidates
from freeze_spectral_candidate import export_linear, predict_export
from prepare_spectral_holdout import intervals_near


class CrossNightEvaluationTest(unittest.TestCase):
    def test_folds_are_disjoint_and_cover_each_sample_once(self):
        nights = np.array(["old"] * 11 + ["new"] * 23)
        seen = np.zeros(len(nights), dtype=int)
        for held, train, test in night_folds(nights):
            self.assertFalse(set(train) & set(test))
            self.assertEqual({held}, set(nights[test]))
            self.assertNotIn(held, nights[train])
            seen[test] += 1
        np.testing.assert_array_equal(seen, np.ones(34))

    def test_degenerate_nights_rejected(self):
        for groups in (["old"], ["new"], ["old", "third"]):
            with self.assertRaises(ValueError):
                list(night_folds(groups))

    def test_binary_f1_matches_confusion_counts(self):
        actual = metrics([1, 1, 1, 0, 0], [1, 1, 0, 1, 0])
        self.assertEqual((2, 1, 1, 1),
                         tuple(actual[k] for k in ("tp", "fp", "fn", "tn")))
        self.assertAlmostEqual(2 / 3, actual["f1"])

    def test_always_snore_cannot_reach_target_on_current_class_balance(self):
        result = metrics([1] * 21 + [0] * 13, [1] * 34)
        self.assertLess(result["f1"], .8)
        self.assertEqual(13, result["fp"])

    def test_classifier_is_fit_separately_per_night(self):
        x = np.arange(8).reshape(-1, 1)
        y = np.array([0] * 4 + [1] * 4)
        result = evaluate(x, y, ["old"] * 4 + ["new"] * 4,
                          DummyClassifier(strategy="most_frequent"))
        self.assertEqual([1] * 4 + [0] * 4, result["predictions"])
        self.assertEqual(0., result["metrics"]["f1"])

    def test_features_do_not_reference_model_scores_or_ids(self):
        for prefixes in FEATURE_SETS.values():
            self.assertTrue(all(p.startswith(("harmonic.", "image.", "hand."))
                                for p in prefixes))

    def test_unknown_predictions_cannot_be_counted_as_correct_negative(self):
        for truth, predicted in (([0], [-1]), ([0], ["UNKNOWN"]), ([1], []), ([], [])):
            with self.assertRaises(ValueError):
                metrics(truth, predicted)

    def test_export_matches_scaler_plus_linear_classifier(self):
        x = np.array([[1., 50.], [2., 70.], [8., 130.], [9., 140.]])
        fitted = candidates()["logistic_c1"].fit(x, [0, 0, 1, 1])
        exported = export_linear(fitted, ["a", "b"])
        test = np.array([[0., 0.], [4., 90.], [11., 200.]])
        np.testing.assert_array_equal(fitted.predict(test), predict_export(exported, test))

    def test_export_rejects_nonfinite_or_wrong_shape(self):
        exported = dict(weights=[1., 2.], bias=0., threshold=0.)
        for x in ([[np.nan, 1.]], [[1.]], [1., 2.]):
            with self.assertRaises(ValueError):
                predict_export(exported, x)

    def test_holdout_excludes_context_overlap_and_buffer(self):
        self.assertTrue(intervals_near((1000, 4000), (2000, 5000)))
        self.assertTrue(intervals_near((1000, 4000), (34000, 36000)))
        self.assertFalse(intervals_near((1000, 4000), (34001, 36000)))


if __name__ == "__main__":
    unittest.main()
