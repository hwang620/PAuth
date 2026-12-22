import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pauth.__main__ import identity_error
from pauth.benchmark import paired_statistics, shared_inputs
from pauth.experiment import SYMBOLS, WORDS, demo, observations
from pauth.physical import (
    CENTER,
    EXCHANGE_US,
    FS,
    REFERENCE,
    SLOT_US,
    TUNED,
    WIDTH,
    adler,
    batch,
    detector,
    geometry,
    update_center,
)
from pauth.protocol import DEMO_KEY, provision, verify


class SingleTriadTests(unittest.TestCase):
    def test_frozen_geometry(self):
        self.assertEqual(EXCHANGE_US, 22040)
        self.assertEqual(len(provision(DEMO_KEY)), 384)
        for cfg in (REFERENCE, TUNED):
            self.assertLess(identity_error(cfg), 1e-11)
            rho = geometry(SYMBOLS, cfg)
            self.assertEqual(rho.shape, (32, 3))
            np.testing.assert_allclose(rho, cfg.scale * geometry(SYMBOLS))
            diffs = np.diff(adler(rho, 1.0) ** 2, axis=1)
            np.testing.assert_array_equal(np.rint(256 * diffs[:, 0] / diffs[:, 1]), WORDS)

    def test_detector_and_command(self):
        with TemporaryDirectory() as work:
            events, slots = demo(Path(work), 42, TUNED)
            self.assertEqual([s["count"] for s in slots], [1209, 1222, 1469])
            self.assertEqual([e["tag_next"] for e in events], [1, 2, 3, 3])
            self.assertEqual([e["confirmed"] for e in events], [1, 1, 3, 3])
            self.assertEqual(events[-1]["decision"], "timeout")
            with (Path(work) / "slots.csv").open(encoding="utf-8") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 3 * len(events))
            for s in slots:
                self.assertEqual(len(s["envelope"]), FS * SLOT_US // 1_000_000 + 1)
                self.assertEqual(len(s["pulses"]), len(s["envelope"]) - len(TUNED.taps) + 1)

    def test_center_estimate_is_causal(self):
        self.assertEqual(update_center(12, None, WIDTH, TUNED), 12)
        self.assertEqual(update_center(12, 1, WIDTH, REFERENCE), 12)
        self.assertAlmostEqual(update_center(4500, 0, WIDTH, TUNED), 3375)
        self.assertLess(abs(update_center(45000, 0, WIDTH, TUNED) - 45000), 3)
        c = np.array([[CENTER, CENTER + 4500, CENTER + 7000]] * 2)
        c[-1, -1] += 50000
        w = np.full_like(c, WIDTH)
        _, beat = batch(np.ones(2), c, w, 0 * c, 0 * w, np.random.default_rng(0), calibration=TUNED)
        np.testing.assert_array_equal(beat[0, :2], beat[1, :2])
        self.assertNotEqual(beat[0, 2], beat[1, 2])

    def test_clean_sampled_alphabet(self):
        c = np.full((len(SYMBOLS), 3), CENTER)
        w = np.full_like(c, WIDTH)

        def measure(sample):
            return batch(
                SYMBOLS,
                c,
                w,
                0 * c,
                0 * w,
                np.random.default_rng(19),
                calibration=TUNED,
                sample_all=sample,
            )

        counts, beats = measure(True)
        fast, expected = measure(False)
        np.testing.assert_allclose(beats, expected)
        self.assertLessEqual(np.max(abs(counts - fast)), 3)
        self.assertTrue(all(verify(v, q, EXCHANGE_US).ok for v, q in zip(counts, WORDS)))
        with self.assertRaises(ValueError):
            detector(FS / 2, None, calibration=TUNED, initial_phase=0)
        invalid, _ = batch(
            SYMBOLS, c, w * 4, 0 * c, 0 * w, np.random.default_rng(6), calibration=TUNED
        )
        self.assertFalse(invalid[-1].any())

    def test_filter_rolloff_and_both_gate_lengths(self):
        c = np.full((1, 3), CENTER)
        for us in (1000, 2000):
            counts, beats = batch(
                SYMBOLS[-1:],
                c,
                np.full_like(c, 500000.0),
                0 * c,
                0 * c,
                np.random.default_rng(1),
                calibration=TUNED,
                gate_us=us,
            )
            _, _, sampled = detector(beats, np.random.default_rng(1), calibration=TUNED, gate_us=us)
            np.testing.assert_array_equal(counts[:, 1:], sampled[:, 1:])
            self.assertGreater(beats[0, -1], 3.2e6)
            self.assertLess(counts[0, -1], beats[0, -1] * us / 1e6 * 0.95)

    def test_benchmark_pairing(self):
        def generate(cfg):
            return observations(np.random.default_rng(205), True, calibration=cfg)

        pairs = list(zip(generate(REFERENCE), generate(TUNED), strict=True))
        self.assertEqual(len(pairs), 3)
        for a, b in pairs:
            self.assertEqual(a[0], b[0])
            for idx in (1, 5, 6):
                np.testing.assert_array_equal(a[idx], b[idx])
            for observation in (a, b):
                np.testing.assert_array_equal(
                    sorted(map(tuple, observation[2])), sorted(map(tuple, observation[4]))
                )

    def test_disjoint_shared_inputs(self):
        q = np.array([12, 12, 12, 23])
        pos = np.array([[1, 2, 3], [1, 2, 3], [2, 3, 4], [3, 4, 5]])
        self.assertEqual(shared_inputs(q, pos, pos[[2, 3, 1, 0]]), 2)
        self.assertEqual(shared_inputs(q, pos, pos), 4)

    def test_paired_report(self):
        samples = {2: dict(reference=0.4, tuned=0.5), 3: dict(reference=0.6, tuned=0.5)}
        self.assertEqual(paired_statistics(samples, 0.5, ">")["status"], "below")
        self.assertEqual(paired_statistics(samples, 0.5, ">=")["seeds_met"], 2)
        self.assertIsNone(paired_statistics(samples, 0.1, "control")["seeds_met"])
