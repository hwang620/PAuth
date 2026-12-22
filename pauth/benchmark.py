"""Paired offline benchmark for two fixed single-triad calibrations."""

import json
from collections import Counter, defaultdict
from dataclasses import asdict

import numpy as np

from .experiment import as_rows, observations, robustness
from .metrics import evaluate, write_csv
from .physical import EXCHANGE_US, FS, REFERENCE, SLOT_US, TUNED
from .protocol import WINDOW_US
from .validation import control_metrics, score


def audit_counts(out, seed=3011, *, quick=False):
    """Replay every tuned 2 ms gate at 20 MS/s, including the shuffled control."""
    out.mkdir(parents=True, exist_ok=True)
    stream = np.random.SeedSequence(seed).spawn(4)[0]

    def replay(sample):
        return observations(
            np.random.default_rng(stream), quick, calibration=TUNED, sample_primary=sample
        )

    summary, complete = [], []
    for fast, sampled in zip(replay(False), replay(True), strict=True):
        name, q, pos, _, neg, bg, _ = fast
        print(f"Checking {name} with {len(q)} sampled triads", flush=True)
        if (
            name != sampled[0]
            or not np.array_equal(q, sampled[1])
            or not np.array_equal(bg, sampled[5])
        ):
            raise ValueError("unpaired detector observations")
        actual, shuffled = sampled[2], sampled[4]
        complete.extend(as_rows(name, "positive", actual, q))
        complete.extend(as_rows(name, "negative", shuffled, q))

        def accepted(data):
            return score(data, q) <= 0.2

        summary.append(
            dict(
                seed=seed,
                environment=name,
                trials=len(q),
                max_edge_difference=int(np.max(abs(actual - pos))),
                positive_changes=int(np.sum(accepted(actual) != accepted(pos))),
                negative_changes=int(np.sum(accepted(shuffled) != accepted(neg))),
                model_tar=np.mean(accepted(pos)),
                sampled_tar=np.mean(accepted(actual)),
                model_far=np.mean(accepted(neg)),
                sampled_far=np.mean(accepted(shuffled)),
                shared_inputs=shared_inputs(q, actual, shuffled),
            )
        )
    write_csv(out / "counts.csv", complete)
    rates, _ = evaluate(complete, out)
    for r, check in zip(summary, rates, strict=True):
        if check["tar"] != r["sampled_tar"] or check["far"] != r["sampled_far"]:
            raise ArithmeticError("sampled scalar and vector decisions disagree")
    write_csv(out / "audit.csv", summary)
    print(f"See {out / 'audit.csv'}")


def shared_inputs(words, positive, negative):
    """Count opposite-label pairs with identical inputs, matching each row at most once.

    All elapsed times in this experiment are equal. Include the provisioned word
    as well as the three counts, and preserve multiplicity within each class.
    """

    def keys(counts):
        return Counter(map(tuple, np.column_stack((words, counts))))

    return sum((keys(positive) & keys(negative)).values())


def collect(out, start=3011, seeds=10, waveform_seeds=3):
    if start < 0 or seeds < 2 or not 0 <= waveform_seeds <= seeds:
        raise ValueError("require start >= 0, seeds >= 2 and 0 <= waveform_seeds <= seeds")
    out.mkdir(parents=True, exist_ok=True)
    controls, stress = [], []
    for i in range(seeds):
        seed = start + i
        streams = np.random.SeedSequence(seed).spawn(4)
        for config in (REFERENCE, TUNED):
            key = dict(seed=seed, calibration=config.name)
            print(f"Seed {seed}, {config.name}", flush=True)
            trials = observations(np.random.default_rng(streams[0]), calibration=config)
            for args in trials:
                _, words, pos, _, neg, _, _ = args
                metrics = control_metrics(*args)
                controls.append(
                    dict(**key, **metrics, shared_inputs=shared_inputs(words, pos, neg))
                )
            rows = robustness(
                np.random.default_rng(streams[2]), waveforms=i < waveform_seeds, calibration=config
            )
            stress.extend(dict(**key, **row) for row in rows)
    write_csv(out / "controls.csv", controls)
    write_csv(out / "stress.csv", stress)
    return controls, stress


def paired_statistics(samples, target, relation):
    """Summarize only aligned seed pairs. Rates are fractions except for the pp columns."""
    seeds = sorted(samples)
    values = np.asarray([[samples[s][c.name] for c in (REFERENCE, TUNED)] for s in seeds])
    a, b = values.T
    delta = (b - a) * 100
    mean = float(np.mean(b))
    if relation == "control":
        status, hits = "different population", None
    else:
        # Treat numerical round-off at an inclusive boundary as equality.
        compare = np.greater_equal if relation == ">=" else np.greater
        passed = compare(np.round(b, 12), target)
        status = "met" if compare(round(mean, 12), target) else "below"
        hits = int(passed.sum())
    return dict(
        seeds=len(seeds),
        reference=float(a.mean()),
        tuned=mean,
        delta_pp=delta.mean(),
        delta_sd_pp=delta.std(ddof=1) if len(delta) > 1 else None,
        tuned_sd_pp=100 * b.std(ddof=1) if len(b) > 1 else None,
        tuned_min=b.min(),
        tuned_max=b.max(),
        seeds_met=hits,
        status=status,
    )


def report(out, controls, stress):
    seeds = sorted({row["seed"] for row in controls})
    waveform = sorted({row["seed"] for row in stress if row["axis"] == "snr_db"})
    metadata = dict(
        seeds=seeds,
        waveform_seeds=waveform,
        numpy=np.__version__,
        sample_rate_hz=FS,
        slot_us=SLOT_US,
        exchange_us=EXCHANGE_US,
        deadline_us=WINDOW_US,
        tolerance=0.20,
        calibrations=[asdict(c) for c in (REFERENCE, TUNED)],
    )
    (out / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in controls:
        key = row["environment"]
        grouped[key][row["seed"]][row["calibration"]] = row["tar"]
    pairs = []
    for name, samples in grouped.items():
        stats = paired_statistics(samples, 0, "control")
        pairs.append(
            dict(
                environment=name,
                **{k: stats[k] for k in ("seeds", "reference", "tuned", "delta_pp")},
            )
        )
    write_csv(out / "paired.csv", pairs)


def run(out, start=3011, seeds=10, waveform_seeds=3):
    report(out, *collect(out, start, seeds, waveform_seeds))
    print(f"See {out / 'paired.csv'}")
