import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pauth.physical import CENTER, WIDTH, adler, geometry
from pauth.protocol import (
    ALPHABET,
    DEMO_KEY,
    Reader,
    Reason,
    Tag,
    encode,
    lookup,
    provision,
    symbol,
    verify,
)


def ideal(n):
    return np.rint(adler(geometry(symbol(DEMO_KEY, n)) * WIDTH, WIDTH) * 0.001).astype(int)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.table = provision(DEMO_KEY)

    def test_table(self):
        self.assertEqual(len(self.table), 384)
        self.assertEqual(len(set(map(encode, ALPHABET))), 32)
        for i in range(256):
            self.assertEqual(lookup(self.table, i), encode(symbol(DEMO_KEY, i)))
        self.assertNotEqual(self.table, provision(b"second test key"))
        for bad in (-1, 256):
            with self.assertRaises(ValueError):
                lookup(self.table, bad)
        with self.assertRaises(ValueError):
            Tag(b"")
        with self.assertRaises(ValueError):
            Tag(bytes(384))

    def test_boundary_integer_comparison(self):
        self.assertTrue(verify((1, 2, 3), 128, 24000).ok)
        self.assertEqual(verify((1, 2, 3), 127, 24000).reason, Reason.MISMATCH)
        self.assertTrue(verify((1, 2, 3), 192, 24000).ok)
        self.assertFalse(verify((1, 2, 3), 193, 24000).ok)
        for t in (0, -1, 24001, np.nan, np.inf):
            self.assertEqual(verify((1, 2, 3), 128, t).reason, Reason.TIMEOUT)
        with self.assertRaises(ValueError):
            verify((1, 2, 3), 4096, 24000)

    def test_malformed_counts(self):
        for counts in [(0, 2, 3), (4, 3, 2), (1, 2, 2), (1, 3, 65536), (2.1, 3, 4), (1, 2)]:
            self.assertEqual(verify(counts, 128, 2000).reason, Reason.COUNTS)

    def test_rejection_and_power_loss(self):
        with TemporaryDirectory() as work:
            db = Path(work) / "nvm.sqlite"
            tag = Tag(self.table, db)
            with self.assertRaises(RuntimeError):
                tag.finish(ideal(0), 22000, CENTER)
            tag.wake()
            d, ack = tag.finish(ideal(0), 24001, CENTER)
            self.assertFalse(d.ok)
            self.assertIsNone(ack)
            self.assertEqual(tag.index, 0)
            tag.wake()
            with self.assertRaisesRegex(RuntimeError, "power loss"):
                tag.finish(ideal(0), 22000, CENTER, lambda: self.fail_after_commit(tag))
            tag.close()
            tag = Tag(self.table, db)
            self.assertEqual(tag.index, 1)
            tag.wake()
            d, ack = tag.finish(ideal(0), 22000, CENTER)
            self.assertFalse(d.ok)
            self.assertIsNone(ack)
            self.assertEqual(tag.index, 1)
            tag.close()
            with self.assertRaises(ValueError):
                Tag(provision(b"different"), db)

    def fail_after_commit(self, tag):
        self.assertEqual(tag.index, 1)
        raise RuntimeError("power loss")

    def test_exhaustion_survives_restart(self):
        with TemporaryDirectory() as work:
            db = Path(work) / "state.db"
            tag = Tag(self.table, db)
            for i in range(256):
                tag.wake()
                self.assertTrue(tag.finish(ideal(i), 22040, CENTER)[0].ok, i)
            tag.close()
            tag = Tag(self.table, db)
            self.assertEqual(tag.index, 256)
            tag.wake()
            self.assertEqual(tag.finish(ideal(0), 22040, CENTER)[0].reason, Reason.EXHAUSTED)
            tag.close()

    def test_ack_recovery_and_retry(self):
        reader = Reader(DEMO_KEY)
        self.assertFalse(reader.receive(None, CENTER))
        self.assertEqual((reader.confirmed, reader.index), (0, 1))
        reader.receive(None, CENTER)
        self.assertEqual(reader.index, 0)
        reader.receive(None, CENTER)
        self.assertTrue(reader.receive(CENTER + 50000, CENTER))
        self.assertEqual(reader.confirmed, 2)
        reader = Reader(DEMO_KEY, 255)
        reader.receive(None, CENTER)
        self.assertEqual(reader.index, 255)
        reader.receive(CENTER + 50000, CENTER)
        with self.assertRaises(ValueError):
            reader.ratio()
