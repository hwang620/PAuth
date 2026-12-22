import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pauth.channel import PRESETS, activity_counts, biases
from pauth.experiment import observations
from pauth.physical import EXCHANGE_US, Profile, batch, estimate, scan
from pauth.protocol import WINDOW_US, verify
from pauth.validation import controls, score


class CalibrationTests(unittest.TestCase):
    def test_count_oracle(self):
        rng = np.random.default_rng(2)
        counts = rng.integers(0, 65536, (1024, 3))
        counts[:512].sort(axis=1)
        q = rng.integers(1, 4096, len(counts))
        actual = score(counts, q)
        ref = [verify(c, w, EXCHANGE_US) for c, w in zip(counts, q)]
        np.testing.assert_array_equal(actual, [r.error for r in ref])
        np.testing.assert_array_equal(actual <= 0.2, [r.ok for r in ref])
        self.assertLessEqual(EXCHANGE_US, WINDOW_US)

    def test_empirical_width_quantiles(self):
        for name, spec in PRESETS.items():
            _, w = biases(np.random.default_rng(9), 40000, name)
            np.testing.assert_allclose(
                np.quantile(abs(w), [0.5, 0.9]), [spec.median, spec.p90], rtol=0.04
            )

    def test_sweep_outliers(self):
        spec = Profile(480e6, 300e3)
        _, f, y = scan(spec, np.random.default_rng(3), noise=0)
        y[9] = -1
        y[np.argmin(abs(f - spec.center))] = 1.0
        p = estimate(f, y)
        self.assertLess(abs(p.center - spec.center), 100)
        self.assertLess(abs(p.width - spec.width), 100)

    def test_unusable_profile(self):
        c = np.full((1, 3), 480e6)
        w = np.full((1, 3), 300e3)
        result, _ = batch(np.array([1.0]), c, w, c * 0, -w, np.random.default_rng(30))
        self.assertFalse(result.any())

    def test_two_controls(self):
        with TemporaryDirectory() as work:
            primary, _, rows = controls(np.random.default_rng(33), Path(work), True)
            self.assertEqual(len(primary), 3)
            for rate, row in zip(primary, rows):
                self.assertEqual(rate["tar"], row["tar"])
                self.assertEqual(rate["far"], row["shuffle_far"])
                self.assertTrue(0 < row["fully_exposed"] < row["trials"])
        background, full = activity_counts(np.random.default_rng(1), 40000)
        self.assertAlmostEqual(full.mean(), (24000 - 6040) / 79000, delta=0.012)
        self.assertTrue((background[full] > 0).all())
        self.assertTrue((background.sum(axis=1) == 0).any())

    def test_paired_gates(self):
        for _, q, pos, short, shuffled, _, _ in observations(np.random.default_rng(2027)):
            np.testing.assert_array_equal(np.sort(pos, axis=0), np.sort(shuffled, axis=0))
            self.assertLessEqual(abs(pos - 2 * short).max(), 1)
            self.assertGreater(np.mean(score(pos, q) <= 0.2), np.mean(score(short, q) <= 0.2))
