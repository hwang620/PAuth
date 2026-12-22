"""Offline experiments. The stress model is separate from the reference tables."""

import numpy as np

from .channel import PRESETS, activity_counts, biases, channel
from .metrics import FIELDS, wilson, write_csv
from .physical import (
    CENTER,
    EXCHANGE_US,
    PROFILE_US,
    REFERENCE,
    SLOT_US,
    WIDTH,
    Profile,
    adler,
    batch,
    exchange,
    geometry,
    scan,
)
from .protocol import ALPHABET, DEMO_KEY, Reader, Tag, encode, provision, verify

SYMBOLS = np.asarray(ALPHABET)
WORDS = np.array([encode(k) for k in SYMBOLS])
PVT_JITTER = 0.0011


def demo(out, seed, calibration=REFERENCE):
    """Exercise a successful exchange, a missed ACK, recovery and a late wake."""
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    reader, tag = Reader(DEMO_KEY), Tag(provision(DEMO_KEY))
    events, details = [], []
    now = 0
    commands = []
    try:
        for attempt in range(4):
            now += int(rng.integers(20_000, 90_000))
            tag.wake()
            n, k = reader.index, reader.ratio()
            states = [
                Profile(CENTER + j * 5000, WIDTH * scale)
                for j, scale in enumerate((1.0, 1.16, 0.88))
            ]
            slots, elapsed = exchange(
                k,
                states,
                rng,
                noise=0,
                profile_us=PROFILE_US + (3000 if attempt == 3 else 0),
                calibration=calibration,
            )
            counts = [s["count"] for s in slots]
            d, ack = tag.finish(
                counts, elapsed, states[-1].center, on_command=lambda: commands.append(tag.index)
            )
            heard = reader.receive(None if attempt == 1 else ack, states[-1].center)
            events.append(
                dict(
                    wake_us=now,
                    reader_index=n,
                    k=k,
                    elapsed_us=elapsed,
                    decision=d.reason.value,
                    tag_next=tag.index,
                    ack_hz=ack,
                    heard=heard,
                    confirmed=reader.confirmed,
                    commands=len(commands),
                )
            )
            now += elapsed
            for s in slots:
                details.append(
                    dict(
                        attempt=attempt,
                        **{name: val for name, val in s.items() if not isinstance(val, np.ndarray)},
                    )
                )
            if attempt == 0:
                first = slots
                for s in slots:
                    np.savetxt(
                        out / f"sweep_{s['slot']}.csv",
                        np.c_[s["sweep_hz"], s["reflection"]],
                        header="frequency_hz,magnitude",
                        delimiter=",",
                        comments="",
                    )
                np.savez_compressed(
                    out / "baseband.npz",
                    envelope=[s["envelope"] for s in slots],
                    pulses=[s["pulses"] for s in slots],
                )
    finally:
        tag.close()
    write_csv(out / "sessions.csv", events)
    write_csv(out / "slots.csv", details)
    return events, first


def observations(rng, quick=False, *, calibration=REFERENCE, sample_primary=False):
    """Paired positive observations, a shuffle and an independent background stream."""
    for name, size in (("Office", 2000), ("Hallway", 5000), ("Courier", 5000)):
        n = 128 if quick else size
        idx = rng.integers(0, len(SYMBOLS), n)
        states = channel(rng, n, environment=name)
        seed = rng.integers(2**32)
        counts, _ = batch(
            SYMBOLS[idx],
            *states,
            np.random.default_rng(seed),
            calibration=calibration,
            sample_all=sample_primary,
        )
        short, _ = batch(
            SYMBOLS[idx],
            *states,
            np.random.default_rng(seed),
            gate_us=1000,
            calibration=calibration,
        )
        bg, exposed = activity_counts(rng, n)
        yield name, WORDS[idx], counts, short, rng.permutation(counts), bg, exposed


def as_rows(env, label, counts, words):
    for c, q in zip(counts, words):
        yield dict(zip(FIELDS, (env, label, *map(int, c), int(q), EXCHANGE_US)))


def labeled_trials(rng, quick=False):
    """The original shuffled-observation control remains the primary classifier."""
    for env, words, pos, _, shuffled, _, _ in observations(rng, quick):
        yield from as_rows(env, "positive", pos, words)
        yield from as_rows(env, "negative", shuffled, words)


def profiling(rng, n):
    rows = []
    for name, params in PRESETS.items():
        bias_c, bias_w = biases(rng, n, name)
        for c, w in zip(bias_c[:, 0], bias_w[:, 0]):
            truth = Profile(
                CENTER + rng.uniform(-10e6, 10e6), params.width * rng.uniform(0.85, 1.15)
            )
            effective = Profile(truth.center + c, max(50e3, truth.width + w))
            profile, _, _ = scan(effective, rng, noise=0.003)
            rows.append(
                dict(
                    environment=name,
                    center_error_khz=abs(profile.center - truth.center) / 1e3,
                    width_error_khz=abs(profile.width - truth.width) / 1e3,
                )
            )
    return rows


def robustness(rng, quick=False, *, waveforms=True, calibration=REFERENCE):
    """Paired placement tests and a separate sampled SNR sweep."""
    n = 48 if quick else 500
    rows = []

    def run(axis, value, *, snr=None, size=n, sensitivity=0.0, paired_seed=None, **options):
        local = np.random.default_rng(paired_seed) if paired_seed is not None else rng
        idx = local.integers(0, len(SYMBOLS), size)
        k, q = SYMBOLS[idx], WORDS[idx]
        states = channel(local, size, **options)
        seed = int(local.integers(0, 2**32))
        missing = states[1][:, 0] < sensitivity

        def measure(equalize):
            counts, _ = batch(
                k,
                *states,
                np.random.default_rng(seed),
                equalize=equalize,
                snr_db=snr,
                calibration=calibration,
            )
            counts[missing] = 0
            good = sum(verify(c, w, EXCHANGE_US).ok for c, w in zip(counts, q))
            return counts, good

        counts, good = measure(True)
        ref = adler(geometry(k, calibration) * WIDTH, WIDTH) * SLOT_US / 1e6
        # Report the same count baseline at two fixed windows.
        deviation = np.max(abs(counts / ref - 1), axis=1)
        static = int(np.sum(deviation <= 0.10))
        common = measure(False)[1] / size if axis == "courier_m" else None
        lo, hi = wilson(good, size)
        rows.append(
            dict(
                axis=axis,
                value=value,
                trials=size,
                accepted=good,
                pauth=good / size,
                lower95=lo,
                upper95=hi,
                absolute=static / size,
                common=common,
                absolute_3pct=float(np.mean(deviation <= 0.03)),
                missed_profile=int(missing.sum()),
            )
        )

    for d in range(1, 13):
        run(
            "hallway_m",
            d,
            environment="Hallway",
            width=WIDTH * (2 / d) ** 0.42,
            jitter=90 + 1.7 * d**2,
            spread=0.0004,
            fading=0.061,
            sensitivity=133.5e3,
        )
    for d in range(1, 6):
        run(
            "courier_m",
            d,
            environment="Courier",
            width=WIDTH * (2 / d) ** 0.55,
            jitter=70 + 27 * d,
            fading=0.035,
            event_probability=1 - np.exp(-0.08 * max(d - 3, 0) ** 3),
        )
    # Keep the RNG stream for the other scenarios independent of waveform settings.
    snr_seed = int(rng.integers(0, 2**32))
    if waveforms:
        for db in range(-6, 31, 2):
            run(
                "snr_db",
                db,
                snr=db,
                size=24 if quick else 128,
                environment="Hallway",
                gain_sigma=10 ** (-db / 20) / np.sqrt(32),
                paired_seed=snr_seed,
            )
    for v in (0, 2, 4, 6, 8):
        run(
            "speed_mps",
            v,
            width=WIDTH,
            drift=3000 * v,
            fading=0.009 * v,
            spread=0.00045 + 0.00115 * v,
            jitter=120 + 11.5 * v**3,
        )

    # A single fractional residual is calibrated on cross-device variation.
    # Bias and thermal sweeps use exactly the same coefficient.
    def pvt(axis, value, width, offset, fading=0.01):
        run(axis, value, width=width, offset=offset, fading=fading, jitter=PVT_JITTER * width)

    for tag in range(1, 9):
        pvt("tag", tag, width=WIDTH * (1 + (tag - 1) * 0.045), offset=(tag - 1) * 2e6, fading=0.008)
    for v in range(120, 451, 30):
        pvt(
            "bias_mv",
            v,
            width=WIDTH * (1 + (v - 250) * 0.0016),
            offset=(v - 250) * 15000,
            fading=0.01,
        )
    for t in range(0, 61, 4):
        pvt("temp_c", t, width=WIDTH * (1 + (t - 25) * 0.006), offset=(t - 25) * 60e3, fading=0.01)
    for h in range(168):
        run(
            "hours", h, size=6, width=WIDTH * (1 + 0.035 * np.sin(2 * np.pi * h / 24) + h * 0.00025)
        )
    for count in range(1, 9):
        coupling = count - 1
        run(
            "concurrent",
            count,
            width=WIDTH,
            offset=120e3 * coupling,
            fading=0.024 * coupling,
            spread=0.0005,
            jitter=125 + 460 * coupling,
        )
    return rows
