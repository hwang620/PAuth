"""Shared evaluation for exported counts and simulated observations."""

import csv
from pathlib import Path

import numpy as np

from .protocol import verify

FIELDS = ("environment", "label", "c1", "c2", "c3", "target_q", "elapsed_us")


def write_csv(path, rows, fields=None):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_counts(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or set(FIELDS) - set(reader.fieldnames):
            raise ValueError(f"required columns: {', '.join(FIELDS)}")
        for row in reader:
            try:
                env, label = row["environment"].strip(), row["label"]
                if not env or label not in ("positive", "negative"):
                    raise ValueError("invalid environment or label")
                yield dict(environment=env, label=label, **{k: int(row[k]) for k in FIELDS[2:]})
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f"invalid row {reader.line_num}") from exc


def roc(positive, negative):
    """Sweep finite scores by tie group. Invalid windows remain rejected."""
    pos, neg = np.sort(positive), np.sort(negative)
    if not len(pos) or not len(neg):
        raise ValueError("both label classes are required for ROC")
    thresholds = np.union1d(pos, neg)
    thresholds = np.r_[-1.0, thresholds[np.isfinite(thresholds)]]
    tar = np.searchsorted(pos, thresholds, side="right") / len(pos)
    far = np.searchsorted(neg, thresholds, side="right") / len(neg)
    gap = tar + far - 1
    meets = np.flatnonzero(gap >= 0)
    eer = None
    if len(meets):
        j = int(meets[0])
        w = -gap[j - 1] / (gap[j] - gap[j - 1])
        eer = float(far[j - 1] + w * (far[j] - far[j - 1]))
    return thresholds, tar, far, eer


def evaluate(rows, out):
    groups, decisions = {}, []
    for row in rows:
        env, label = row["environment"], row["label"]
        d = verify((row["c1"], row["c2"], row["c3"]), row["target_q"], row["elapsed_us"])
        groups.setdefault(env, {"positive": [], "negative": []})[label].append(d)
        decisions.append(
            dict(
                **row, reason=d.reason.value, relative_error=d.error if np.isfinite(d.error) else ""
            )
        )
    if not groups:
        raise ValueError("empty dataset")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "decisions.csv", decisions)
    summary, curves = [], []
    for env, labels in groups.items():
        pos, neg = labels["positive"], labels["negative"]
        tp, fp = sum(d.ok for d in pos), sum(d.ok for d in neg)
        eer = None
        if pos and neg:
            th, tar, far, eer = roc([d.error for d in pos], [d.error for d in neg])
            curves.extend(
                dict(environment=env, threshold=t, tar=a, far=b) for t, a, b in zip(th, tar, far)
            )
        summary.append(
            dict(
                environment=env,
                positives=len(pos),
                negatives=len(neg),
                true_accepts=tp,
                false_accepts=fp,
                tar=tp / len(pos) if pos else None,
                far=fp / len(neg) if neg else None,
                eer=eer,
            )
        )
    write_csv(out / "rates.csv", summary)
    write_csv(out / "roc.csv", curves, ["environment", "threshold", "tar", "far"])
    return summary, curves


def wilson(success, n):
    z = 1.95996398454
    p = success / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return max(0, mid - margin), min(1, mid + margin)
