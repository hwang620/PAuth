import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pauth.experiment import labeled_trials
from pauth.metrics import evaluate, load_counts, roc, write_csv


class EvaluationTests(unittest.TestCase):
    def test_roc(self):
        self.assertEqual(roc([0.1, 0.2], [0.3, 0.4])[-1], 0.0)
        self.assertEqual(roc([0.1], [0.1])[-1], 0.5)
        self.assertIsNone(roc([np.inf], [np.inf])[-1])
        self.assertAlmostEqual(roc([0, 1], [0, 2])[-1], 0.5)
        with self.assertRaises(ValueError):
            roc([], [1.0])

    def test_counts_roundtrip(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "counts.csv"
            data = list(labeled_trials(np.random.default_rng(7), True))
            write_csv(path, data)
            self.assertEqual(list(load_counts(path)), data)
            rates, curves = evaluate(load_counts(path), Path(work))
            self.assertEqual(len(rates), 3)
            self.assertTrue(curves)
            single, curves = evaluate(data[:2], Path(work))
            self.assertFalse(curves)
            self.assertIsNone(single[0]["far"])
            path.write_text("wrong,header\n1,2\n")
            with self.assertRaises(ValueError):
                list(load_counts(path))
