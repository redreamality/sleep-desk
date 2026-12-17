import unittest

import numpy as np

from evaluate_visual_sound_rules import fixed_rule, longest_run, morphology
from evaluate_visual_harmonics import harmonic_morphology, rule


class VisualRulesTest(unittest.TestCase):
    def test_longest_run_does_not_bridge_silence(self):
        self.assertAlmostEqual(.03, longest_run([1, 1, 0, 1, 1, 1, 0]))
        self.assertEqual(0., longest_run([]))

    def test_thresholds_are_explicit(self):
        base = dict(stack_longest_s=.18, low_share=.65, broadband_jump_max_db=0.)
        self.assertEqual("snore", fixed_rule(base))
        self.assertEqual("background_or_unclear",
                         fixed_rule(dict(base, stack_longest_s=.17)))
        self.assertEqual("rustle_contact",
                         fixed_rule(dict(base, stack_longest_s=0., broadband_jump_max_db=7.)))

    def test_silence_is_finite_and_not_snore(self):
        for n in (1, 100, 32000):
            features = morphology(np.zeros(n))
            self.assertTrue(all(np.isfinite(v) for v in features.values()))
            self.assertNotEqual("snore", fixed_rule(features))

    def test_sustained_synthetic_harmonics_form_ridges(self):
        t = np.arange(48000) / 16000
        envelope = ((t >= 1.) & (t < 1.8)).astype(float)
        y = envelope * sum(.04 * np.sin(2 * np.pi * f * t) for f in (120, 240, 360))
        self.assertEqual("snore", fixed_rule(morphology(y)))

    def test_features_are_gain_invariant_above_numeric_floor(self):
        t = np.arange(48000) / 16000
        rng = np.random.default_rng(3)
        # Keep spectral peak candidates above the rule's explicit -110 dB gate.
        y = .003 * rng.normal(size=len(t))
        y += ((t >= 1.) & (t < 1.8)) * sum(
            .04 * np.sin(2 * np.pi * f * t) for f in (120, 240, 360))
        a, b = morphology(y), morphology(y * .5)
        for name in a:
            self.assertAlmostEqual(a[name], b[name], places=6, msg=name)

    def test_invalid_inputs_rejected(self):
        for y in ([], [np.nan], [[1.]]):
            with self.assertRaises(ValueError):
                morphology(y)

    def test_harmonic_translation_accepts_modulated_comb_not_silence(self):
        t = np.arange(48000) / 16000
        envelope = ((t >= 1.) & (t < 1.8)).astype(float)
        y = envelope * sum(.04 * np.sin(2 * np.pi * f * t)
                           for f in (120, 240, 360, 480))
        self.assertEqual("snore", rule(harmonic_morphology(y)))
        self.assertNotEqual("snore", rule(harmonic_morphology(np.zeros_like(y))))

    def test_one_tone_does_not_form_a_harmonic_stack(self):
        t = np.arange(48000) / 16000
        y = ((t >= 1.) & (t < 1.8)) * .1 * np.sin(2 * np.pi * 120 * t)
        self.assertNotEqual("snore", rule(harmonic_morphology(y)))


if __name__ == "__main__":
    unittest.main()
