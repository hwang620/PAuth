import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pauth.__main__ import identity_error
from pauth.experiment import demo
from pauth.inventory import inventory
from pauth.physical import (
    CENTER,
    WIDTH,
    Profile,
    adler,
    detector,
    estimate,
    exchange,
    geometry,
    phase_sweep,
    placement,
    scan,
)
from pauth.protocol import ALPHABET, encode, target, verify


class PhysicalTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_estimator(self):
        state = Profile(CENTER + 1.234e6, 313e3)
        p, f, y = scan(state, self.rng, noise=0)
        self.assertLess(abs(p.center - state.center), 100)
        self.assertLess(abs(p.width - state.width), 100)
        for x, v in [
            (f, np.ones_like(y)),
            (f[::-1], y),
            (f[:-1], y),
            (f[:2], y[:2]),
            (f, y * np.nan),
        ]:
            with self.assertRaises(ValueError):
                estimate(x, v)

    def test_geometry(self):
        self.assertLess(identity_error(), 1e-11)
        for k in ALPHABET:
            a, b, c = geometry(k)
            self.assertAlmostEqual((b - a) / (c - b), k)
            for common in (0.8, 1.0, 1.2):
                x, y, z = adler(geometry(k) * common, 1.0)
                self.assertAlmostEqual((x * x - y * y) / (y * y - z * z), target(k), places=10)
        np.testing.assert_allclose(adler([-1, 0, 0.9, 1], 1), 0)

    def test_edge_equalization(self):
        rho = geometry(0.8)
        width = np.array([100.0, 117.0, 82.0])
        d = placement(rho, 100.0, width)
        np.testing.assert_allclose(adler(d, width) ** 2, 100**2 * (rho**2 - 1))
        np.testing.assert_allclose(placement(rho, 100.0, 105.0), rho * 100)
        np.testing.assert_allclose(placement(rho, 100.0, width, False), rho * 100)
        self.assertFalse(np.allclose(placement(rho, 100.0, 105.01), rho * 100))

    def test_phase(self):
        x, rate, _, _ = phase_sweep()
        self.assertLess(np.max(abs(rate - adler(x, 1.0))), 0.02)

    def test_pulses(self):
        _, _, counts = detector(np.array([0, 300000, 510000]), self.rng)
        np.testing.assert_allclose(counts, [0, 600, 1020], atol=1)
        self.assertEqual(counts[0], 0)
        with self.assertRaises(ValueError):
            detector(10e6, self.rng)

    def test_mirrored_tones(self):
        for side in (-1, 1):
            states = [
                Profile(CENTER + 5000 * i, WIDTH * w) for i, w in enumerate([1.0, 1.18, 0.82])
            ]
            slots, elapsed = exchange(1.0, states, self.rng, side=side)
            self.assertTrue(verify([s["count"] for s in slots], encode(1.0), elapsed).ok)
            for slot in slots:
                self.assertGreater(side * (slot["tone_hz"] - slot["center_hz"]), 0)

    def test_demo(self):
        with TemporaryDirectory() as work:
            events, _ = demo(Path(work), 42)
            self.assertEqual([e["confirmed"] for e in events], [1, 1, 3, 3])
            self.assertEqual([e["commands"] for e in events], [1, 2, 3, 3])
            self.assertEqual(events[-1]["decision"], "timeout")

    def test_inventory(self):
        events = inventory(8, self.rng)
        ok = [r for r in events if r["status"] == "accept"]
        self.assertEqual(sorted(e["tag"] for e in ok), list(range(8)))
        self.assertTrue(any(e["status"] == "busy" for e in events))
        self.assertTrue(all(r["confirmed"] == r["tag_next"] for r in ok))
