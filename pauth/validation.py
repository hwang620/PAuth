"""Counter controls and deterministic repeat runs."""

from collections import defaultdict

import numpy as np

from .experiment import as_rows, observations, robustness
from .metrics import evaluate, load_counts, roc, write_csv
from .physical import REFERENCE


def controls(rng, out, quick, calibration=REFERENCE):
    """Keep original shuffled controls and independently score the passive workload."""
    primary, background, gates = [], [], []
    for name, words, pos, short, shuffled, bg, exposed in observations(
        rng, quick, calibration=calibration
    ):
        primary.extend(as_rows(name, "positive", pos, words))
        primary.extend(as_rows(name, "negative", shuffled, words))
        stats = control_metrics(name, words, pos, short, shuffled, bg, exposed)
        gates.append(stats)
        for row, flag in zip(as_rows(name, "negative", bg, words), exposed):
            background.append(dict(**row, full_window=int(flag)))
    write_csv(out / "counts.csv", primary)
    write_csv(out / "background.csv", background)
    write_csv(out / "controls.csv", gates)
    rates, curves = evaluate(load_counts(out / "counts.csv"), out)
    # A second pass through the same scalar integer evaluator checks the vector metrics.
    positives = [r for r in primary if r["label"] == "positive"]
    scores, _ = evaluate(positives + list(load_counts(out / "background.csv")), out / "background")
    for std, noise, check in zip(rates, scores, gates, strict=True):
        for key, expected in [
            (std["tar"], check["tar"]),
            (std["far"], check["shuffle_far"]),
            (noise["far"], check["background_far"]),
            (std["eer"], check["shuffle_eer"]),
            (noise["eer"], check["background_eer"]),
        ]:
            if not np.isclose(key, expected, atol=1e-12):
                raise ArithmeticError("count and vector scores disagree")
    return rates, curves, gates


def score(counts, words):
    """Vectorized Eq. 22 for the seed study, preserving invalid windows as infinity."""
    a, b, c = np.asarray(counts, dtype=np.int64).T
    valid = (a > 0) & (a < b) & (b < c) & (c <= 65535)
    expected = words * (c * c - b * b)
    delta = abs(256 * (b * b - a * a) - expected)
    return np.divide(delta, expected, out=np.full(len(a), np.inf), where=valid)


def control_metrics(name, words, pos, short, shuffled, bg, exposed):
    long_score, short_score, shuffle, background = (
        score(data, words) for data in (pos, short, shuffled, bg)
    )
    return dict(
        environment=name,
        trials=len(pos),
        short_tar=float(np.mean(short_score <= 0.20)),
        tar=float(np.mean(long_score <= 0.20)),
        shuffle_far=float(np.mean(shuffle <= 0.20)),
        shuffle_eer=roc(long_score, shuffle)[-1],
        background_far=float(np.mean(background <= 0.20)),
        background_eer=roc(long_score, background)[-1],
        fully_exposed=int(exposed.sum()),
        conditional_far=float(np.mean(background[exposed] <= 0.20)) if exposed.any() else None,
    )


def repeat(out, start=101, n=10, waveforms=False):
    """Fixed parameter repeats. Output variability across seeds, not hardware uncertainty."""
    if n < 2:
        raise ValueError("at least two seeds required")
    out.mkdir(parents=True, exist_ok=True)
    results, tests = [], []
    for seed in range(start, start + n):
        streams = np.random.SeedSequence(seed).spawn(4)
        for args in observations(np.random.default_rng(streams[0])):
            results.append(dict(seed=seed, **control_metrics(*args)))
        stress = robustness(np.random.default_rng(streams[2]), waveforms=waveforms)
        tests.extend(
            dict(seed=seed, axis=r["axis"], value=r["value"], metric="pauth", simulation=r["pauth"])
            for r in stress
        )
    write_csv(out / "seeds.csv", results)
    write_csv(out / "points.csv", tests)
    metrics = defaultdict(list)
    for row in results:
        for col in (
            "tar",
            "short_tar",
            "shuffle_far",
            "shuffle_eer",
            "background_far",
            "background_eer",
            "conditional_far",
        ):
            metrics[row["environment"], col].append(row[col] * 100)
    for row in tests:
        metrics[row["axis"], f"{row['metric']}_{row['value']}"].append(row["simulation"] * 100)
    summary = [
        dict(
            group=key[0],
            metric=key[1],
            seeds=n,
            mean_pct=np.mean(v),
            sd_pp=np.std(v, ddof=1),
            min_pct=min(v),
            max_pct=max(v),
        )
        for key, v in metrics.items()
    ]
    write_csv(out / "statistics.csv", summary)
    print(f"See {out / 'statistics.csv'}")
