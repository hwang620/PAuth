"""Baseband model. Frequencies are in Hz, including locking half-widths."""

from dataclasses import dataclass

import numpy as np

from .protocol import ANCHOR, STEP

CENTER = 480e6
WIDTH = 300e3
SLOT_US = 2000
PROFILE_US = 16000
GAP_US = 20
EXCHANGE_US = PROFILE_US + 3 * SLOT_US + 2 * GAP_US
FS = 20_000_000


@dataclass(frozen=True)
class Calibration:
    """Global reader calibration and a fixed envelope filter, shared by all symbols."""

    name: str
    scale: float
    taps: tuple[int, ...]
    lower: float
    upper: float
    memory: float = 0.0
    tracking_fraction: float = 0.015


REFERENCE = Calibration("reference", 1.0, (1, 1, 1, 1), 0.85, 1.35)
TUNED = Calibration("tuned", 1.5, (-1, 1, 6, 10, 6, 1, -1), 0.87, 1.28, memory=0.5)


@dataclass(frozen=True)
class Profile:
    center: float
    width: float

    def __post_init__(self):
        if not (0 < self.center < np.inf and 0 < self.width < np.inf):
            raise ValueError("invalid profile")


def reflection(f, state, rng, noise=0.01):
    """Smooth reflection dip. Half-depth edges are one half-width from center."""
    d = abs((f - state.center) / state.width)
    return 0.12 + 0.8 / (1 + np.exp(np.clip(18 * (1 - d), -60, 60))) + rng.normal(0, noise, len(f))


def estimate(f, magnitude):
    """Interpolate the nearest half-depth crossings around the deepest dip."""
    f, y = np.asarray(f, float), np.asarray(magnitude, float)
    if (
        f.ndim != 1
        or y.shape != f.shape
        or len(f) < 9
        or not np.all(np.diff(f) > 0)
        or not np.isfinite(f).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid sweep")
    baseline = np.median(np.r_[y[:4], y[-4:]])
    # Median neighborhoods keep one outlier from defining the entire dip.
    filtered = np.median(np.lib.stride_tricks.sliding_window_view(y, 3), axis=1)
    y = np.r_[y[0], filtered, y[-1]]
    bottom = np.median(y[np.abs(y - filtered.min()) <= 0.08])
    if not np.isfinite(bottom) or baseline - bottom < 0.25:
        raise ValueError("no reflection dip")
    level = (baseline + bottom) / 2
    i = int(filtered.argmin()) + 1
    left = np.flatnonzero(y[:i] >= level)
    right = np.flatnonzero(y[i:] >= level)
    if not left.size or not right.size:
        raise ValueError("incomplete dip")

    def cross(j):
        return f[j] + (f[j + 1] - f[j]) * (level - y[j]) / (y[j + 1] - y[j])

    lo, hi = cross(left[-1]), cross(i + right[0] - 1)
    return Profile((lo + hi) / 2, (hi - lo) / 2)


def scan(state, rng, previous=None, noise=0.01):
    """One coarse acquisition, then local fine updates for the remaining slots."""
    if previous is None:
        coarse = CENTER + np.arange(-20e6, 20.01e6, 100e3)
        mid = coarse[reflection(coarse, state, rng, noise).argmin()]
    else:
        mid = previous.center
    f = mid + np.arange(-1.5e6, 1.501e6, 5000)
    y = reflection(f, state, rng, noise)
    return estimate(f, y), f, y


def geometry(k, calibration=REFERENCE):
    k = np.asarray(k, float)
    if np.any(~np.isfinite(k) | (k <= 0)):
        raise ValueError("expected positive k")
    rho = np.stack((np.full_like(k, ANCHOR), ANCHOR + k * STEP, ANCHOR + (k + 1) * STEP), axis=-1)
    return calibration.scale * rho


def update_center(current, previous, initial_width, calibration):
    """Smooth small profile fluctuations, following larger shifts without a long lag."""
    if previous is None or calibration.memory == 0:
        return current
    shift = current - previous
    scale = calibration.tracking_fraction * initial_width
    return current - calibration.memory * shift / (1 + (shift / scale) ** 4)


def placement(rho, initial, local, equalize=True):
    """Eqs. 13-20. The 5% condition is strict."""
    changed = np.abs(local - initial) > 0.05 * initial
    corrected = np.sqrt(local**2 + initial**2 * (rho**2 - 1))
    return np.where(changed & equalize, corrected, initial * rho)


def adler(detuning, width):
    """Locked slots have zero beat and cannot complete a valid triad."""
    return np.sqrt(np.maximum(np.asarray(detuning) ** 2 - np.asarray(width) ** 2, 0.0))


def phase_sweep():
    """Independent numerical check of Adler's ODE and its baseband spectrum."""
    detuning = np.linspace(0.0, 2.5, 201)
    phase = np.zeros_like(detuning)
    samples_per_cycle = 32
    dt = 2 * np.pi / samples_per_cycle
    steps = 4096
    signal = np.empty((steps, len(phase)))
    for i in range(steps + 512):
        if i == 512:
            start = phase.copy()
        if i >= 512:
            signal[i - 512] = np.cos(phase)
        # Midpoint integration in units of inverse locking half-width.
        half = phase + dt / 2 * (detuning - np.sin(phase))
        phase = phase + dt * (detuning - np.sin(half))
    rate = (phase - start) / (steps * dt)
    amplitude = np.abs(np.fft.rfft(signal * np.hanning(steps)[:, None], axis=0))
    bins = np.fft.rfftfreq(steps, 1 / samples_per_cycle)
    db = 20 * np.log10(np.maximum(amplitude / amplitude.max(), 1e-5))
    return detuning, rate, bins, db


def rising(samples, threshold=0.0):
    high = np.asarray(samples) > threshold
    return np.count_nonzero(high[..., 1:] & ~high[..., :-1], axis=-1)


def detector(
    beat_hz, rng, snr_db=None, *, calibration=REFERENCE, initial_phase=None, gate_us=SLOT_US
):
    """Sample the mixed envelope, smooth it and compare with the DC level."""
    freq = np.asarray(beat_hz, dtype=float)[..., None]
    if np.any((freq < 0) | (freq >= FS / 2) | ~np.isfinite(freq)):
        raise ValueError("beat outside Nyquist range")
    t = np.arange(FS * gate_us // 1_000_000 + 1) / FS
    offset = (
        rng.random(freq.shape) if initial_phase is None else np.asarray(initial_phase)[..., None]
    )
    phase = 2 * np.pi * (freq * t + offset)
    # Magnitude of the sum of unit and 0.6-amplitude phasors.
    envelope = np.sqrt(1.36 + 1.2 * np.cos(phase))
    if snr_db is not None:
        envelope += rng.normal(0, 0.42 * 10 ** (-snr_db / 20), envelope.shape)
    # Causal, valid convolution. Both filter responses are symmetric, with unit DC gain.
    taps = calibration.taps
    length = envelope.shape[-1] - len(taps) + 1
    mean = sum(c * envelope[..., i : i + length] for i, c in enumerate(taps)) / sum(taps)
    if snr_db is None and calibration == REFERENCE:
        pulses = mean > 1.1
    else:
        # Schmitt trigger. Inside the dead band keep the last threshold crossing.
        changes = (mean >= calibration.upper) | (mean <= calibration.lower)
        last = np.maximum.accumulate(
            np.where(changes, np.arange(length, dtype=np.int32), 0), axis=-1
        )
        pulses = np.take_along_axis(mean, last, axis=-1) >= calibration.upper
    pulses &= freq > 0
    return envelope, pulses, rising(pulses)


def _edge_counts(beats, phases, calibration, gate_us):
    return np.concatenate(
        [
            detector(
                beats[i : i + 16],
                None,
                calibration=calibration,
                initial_phase=phases[i : i + 16],
                gate_us=gate_us,
            )[2]
            for i in range(0, len(beats), 16)
        ]
    )


def exchange(
    ratio,
    states,
    rng,
    *,
    equalize=True,
    side=1,
    profile_us=PROFILE_US,
    noise=0.01,
    calibration=REFERENCE,
):
    """Sequential closed loop. Each slot only uses its current and past profiles."""
    if len(states) != 3 or side not in (-1, 1):
        raise ValueError("need three states and a common side")
    previous = None
    tracked = None
    slots = []
    for i, (rho, state) in enumerate(zip(geometry(ratio, calibration), states)):
        current, f, y = scan(state, rng, previous, noise)
        if i == 0:
            initial = current.width
        delta = placement(rho, initial, current.width, equalize)
        tracked = update_center(current.center, tracked, initial, calibration)
        tone = tracked + side * float(delta)
        beat = float(adler(tone - state.center, state.width))
        envelope, pulses, count = detector(beat, rng, calibration=calibration)
        slots.append(
            dict(
                slot=i + 1,
                sweep_hz=f,
                reflection=y,
                center_hz=current.center,
                tracked_hz=tracked,
                width_hz=current.width,
                tone_hz=tone,
                beat_hz=beat,
                envelope=envelope,
                pulses=pulses,
                count=int(count),
            )
        )
        previous = current
    return slots, profile_us + 3 * SLOT_US + 2 * GAP_US


def batch(
    k,
    centers,
    widths,
    center_error,
    width_error,
    rng,
    *,
    equalize=True,
    track=True,
    snr_db=None,
    gate_us=SLOT_US,
    calibration=REFERENCE,
    sample_all=False,
):
    """Monte Carlo from local profiles. All channel arrays broadcast to N x 3."""
    rho = geometry(k, calibration)
    local = widths + width_error
    valid = (local > 0).all(axis=1)
    local = np.maximum(1.0, local)
    estimate_hz = centers + center_error
    if not track:
        estimate_hz = estimate_hz[:, :1]
    elif calibration.memory:
        for i in (1, 2):
            estimate_hz[:, i] = update_center(
                estimate_hz[:, i], estimate_hz[:, i - 1], local[:, 0], calibration
            )
    d = placement(rho, local[:, :1], local, equalize) + (estimate_hz - centers)
    beats = adler(d, widths)
    valid &= (beats < FS / 2).all(axis=1)
    beats[~valid] = 0
    if snr_db is None:
        # Number of complete rising edges over a gate with unknown starting phase.
        phases = rng.random(beats.shape)
        counts = np.floor(beats * (gate_us / 1e6) + phases).astype(int)
        # Near the filter roll-off the ideal cycle model can be optimistic.
        # Use the sampled detector there without advancing the experiment RNG.
        edge = (beats >= 3.2e6) | sample_all
        if edge.any():
            counts[edge] = _edge_counts(beats[edge], phases[edge], calibration, gate_us)
    else:
        if gate_us != SLOT_US:
            raise ValueError("sampled gate must use SLOT_US")
        counts = np.concatenate(
            [
                detector(beats[i : i + 8], rng, snr_db, calibration=calibration)[2]
                for i in range(0, len(beats), 8)
            ]
        )
    counts[~valid] = 0
    return counts, beats
