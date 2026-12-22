"""Reader provisioning, integer tag datapath and one-wake state transitions."""

import hashlib
import hmac
import sqlite3
from dataclasses import dataclass
from enum import Enum
from math import inf, isfinite
from numbers import Integral

ANCHOR = 1.5
STEP = 0.25
ALPHABET = tuple(0.05 * 400 ** (i / 31) for i in range(32))
SCALE = 256  # unsigned Q4.8
SLOTS = 256
WINDOW_US = 24_000
ACK_SHIFT_HZ = 50_000
DEMO_KEY = b"PAuth public example, version 1"


def target(k):
    """Eq. 25. Also accepts a NumPy array for offline experiments."""
    return k * (2 * ANCHOR + k * STEP) / (2 * ANCHOR + (2 * k + 1) * STEP)


def encode(k):
    q = round(SCALE * target(k))
    if not 1 <= q <= 4095:
        raise ValueError("unrepresentable target")
    return q


def symbol(key: bytes, index: int) -> float:
    if not key or not 0 <= index < SLOTS:
        raise ValueError("empty key or exhausted schedule")
    digest = hmac.digest(key, b"PAuth-v1" + bytes([index]), "sha256")
    return ALPHABET[digest[0] >> 3]


def provision(key: bytes) -> bytes:
    """Two big-endian 12-bit words per three bytes."""
    words = [encode(symbol(key, i)) for i in range(SLOTS)]
    return b"".join(((a << 12) | b).to_bytes(3, "big") for a, b in zip(words[::2], words[1::2]))


def lookup(table: bytes, index: int) -> int:
    if len(table) != 384 or not 0 <= index < SLOTS:
        raise ValueError("invalid table or index")
    pos = (index // 2) * 3
    word = int.from_bytes(table[pos : pos + 3], "big")
    return word & 4095 if index % 2 else word >> 12


class Reason(str, Enum):
    ACCEPT = "accept"
    TIMEOUT = "timeout"
    COUNTS = "invalid_counts"
    MISMATCH = "mismatch"
    EXHAUSTED = "exhausted"


@dataclass(frozen=True)
class Decision:
    reason: Reason
    error: float = inf

    @property
    def ok(self):
        return self.reason == Reason.ACCEPT


def verify(counts, q, elapsed_us) -> Decision:
    """Eqs. 21-22. Compare with 1/5 exactly, divide only for telemetry."""
    if not isinstance(q, Integral) or not 1 <= q <= 4095:
        raise ValueError("expected a positive 12-bit target")
    if not isfinite(elapsed_us) or not 0 < elapsed_us <= WINDOW_US:
        return Decision(Reason.TIMEOUT)
    if len(counts) != 3 or any(not isinstance(x, Integral) for x in counts):
        return Decision(Reason.COUNTS)
    a, b, c = map(int, counts)
    if not 0 < a < b < c <= 65535:
        return Decision(Reason.COUNTS)
    ideal = int(q) * (c * c - b * b)
    diff = abs(SCALE * (b * b - a * a) - ideal)
    return Decision(Reason.ACCEPT if 5 * diff <= ideal else Reason.MISMATCH, diff / ideal)


class Tag:
    """A single tag with persistent state. Each wake has at most one decision."""

    def __init__(self, table: bytes, database=":memory:"):
        if len(table) != 384 or any(lookup(table, i) == 0 for i in range(SLOTS)):
            raise ValueError("invalid provisioning")
        self.table = table
        self.awake = False
        self.db = sqlite3.connect(database)
        identity = hashlib.sha256(table).digest()
        with self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS state (
                unit INTEGER PRIMARY KEY CHECK(unit=1), schedule BLOB NOT NULL,
                idx INTEGER CHECK(idx BETWEEN 0 AND 255), exhausted INTEGER CHECK(exhausted IN (0,1)))""")
            self.db.execute("INSERT OR IGNORE INTO state VALUES(1,?,0,0)", (identity,))
            bound = self.db.execute("SELECT schedule FROM state").fetchone()[0]
        if bound != identity:
            self.db.close()
            raise ValueError("state belongs to a different schedule")

    @property
    def index(self):
        idx, exhausted = self.db.execute("SELECT idx, exhausted FROM state").fetchone()
        return SLOTS if exhausted else idx

    def wake(self):
        if self.awake:
            raise RuntimeError("previous wake has not ended")
        self.awake = True

    def finish(self, counts, elapsed_us, center_hz, on_command=lambda: None):
        """Returns (decision, ACK frequency or None). Commit precedes any side effect."""
        if not self.awake:
            raise RuntimeError("tag is asleep")
        self.awake = False
        if not isfinite(center_hz) or center_hz <= 0:
            raise ValueError("invalid center")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            n = self.index
            if n == SLOTS:
                return Decision(Reason.EXHAUSTED), None
            d = verify(counts, lookup(self.table, n), elapsed_us)
            if not d.ok:
                return d, None
            self.db.execute("UPDATE state SET idx=?, exhausted=?", (min(n + 1, 255), int(n == 255)))
        on_command()
        return d, center_hz + ACK_SHIFT_HZ

    def close(self):
        self.db.close()


@dataclass
class Reader:
    key: bytes
    confirmed: int = 0
    try_next: bool = False

    @property
    def index(self):
        return self.confirmed + int(self.try_next and self.confirmed < SLOTS - 1)

    def ratio(self):
        return symbol(self.key, self.index)

    def receive(self, ack_hz, center_hz):
        if self.confirmed == SLOTS:
            raise ValueError("schedule exhausted")
        if ack_hz is not None and abs(ack_hz - center_hz - ACK_SHIFT_HZ) <= 5000:
            self.confirmed = self.index + 1
            self.try_next = False
            return True
        self.try_next = not self.try_next
        return False
