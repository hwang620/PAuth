"""Offline channel calibration shared by profiling, classification and stress tests."""

from dataclasses import dataclass

import numpy as np

from .physical import CENTER, GAP_US, SLOT_US
from .protocol import WINDOW_US


@dataclass(frozen=True)
class Environment:
    width: float
    center_sd: float
    median: float
    p90: float
    residual: float


# Frequencies in Hz. Width error quantiles follow Sec. VIII-C for Hallway and Courier.
# Office is an intermediate setting. Residual jitter and carrier widths are assumptions.
PRESETS = {
    "Hallway": Environment(300e3, 950.0, 3100.0, 8900.0, 100.0),
    "Office": Environment(255e3, 3400.0, 6000.0, 15500.0, 135.0),
    "Courier": Environment(220e3, 12000.0, 11600.0, 31400.0, 165.0),
}


def biases(rng, n, environment):
    """Draw a signed center bias and signed Weibull half-width error per wake."""
    env = PRESETS[environment]
    exponent = np.log(env.p90 / env.median) / np.log(np.log(10) / np.log(2))
    extent = env.median * (rng.exponential(size=(n, 1)) / np.log(2)) ** exponent
    return rng.normal(0, env.center_sd, (n, 1)), extent * rng.choice([-1, 1], (n, 1))


def channel(
    rng,
    n,
    *,
    environment="Office",
    width=None,
    jitter=None,
    offset=0.0,
    drift=0.0,
    spread=None,
    fading=0.0,
    event_probability=0.0,
    gain_sigma=0.0,
):
    """The initial edge bias persists. Local innovations vary over the three slots."""
    env = PRESETS[environment]
    width = env.width if width is None else width
    jitter = env.residual if jitter is None else jitter
    spread = jitter / width if spread is None else spread
    base_c, base_w = biases(rng, n, environment)
    centers = CENTER + offset + np.cumsum(rng.normal(0, drift, (n, 3)), axis=1)
    common = width * np.exp(rng.normal(0, fading, (n, 1)))
    widths = common * np.maximum(0.1, 1 + rng.normal(0, spread, (n, 3)))
    # A delayed path can perturb one of the two later edges.
    occurs = rng.random(n) < event_probability
    slot = rng.integers(1, 3, size=n)
    depth = np.clip(rng.normal(0.12, 0.025, n), 0.065, 0.24)
    widths[np.arange(n), slot] *= 1 + occurs * rng.choice([-1, 1], n) * depth
    center_error = base_c + rng.normal(0, jitter, (n, 3))
    # Common uncertainty in the initial amplitude estimate. The local innovation
    # describes differential width updates, including the error after an edge jump.
    gain = rng.normal(0, gain_sigma, (n, 1))
    local_sd = np.where(occurs[:, None], 0.010 * common, jitter)
    width_error = base_w + gain * common + local_sd * rng.normal(size=(n, 3))
    return centers, widths, center_error, width_error


def activity_counts(rng, n):
    """Independent background point process, with the inventory MAC duty cycle.

    Sample a stationary interval, including the length bias of a uniform random
    wake plus sleep cycle. Return the fully exposed subset for a separate score.
    """
    low, high = WINDOW_US + 20_000, WINDOW_US + 90_000
    period = np.sqrt(rng.uniform(float(low) ** 2, float(high) ** 2, n))
    start = rng.random(n) * period
    t = (start[:, None] + np.arange(3) * (SLOT_US + GAP_US)) % period[:, None]
    overlap = np.clip(WINDOW_US - t, 0, SLOT_US) + np.clip(
        t + SLOT_US - period[:, None], 0, SLOT_US
    )
    # Nominal background intensity is 300 kHz, independent of the session.
    counts = rng.poisson(0.3 * overlap)
    return counts, (overlap == SLOT_US).all(axis=1)
