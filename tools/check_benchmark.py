"""Check the generated summary against the per-seed CSV files without rerunning the radio model."""

import argparse
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pauth.benchmark import report  # noqa: E402


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            yield {
                k: v
                if k
                in {"calibration", "environment", "axis", "setting", "source", "status", "relation"}
                else json.loads(v)
                if v
                else None
                for k, v in row.items()
            }


def validate(folder):
    controls, stress = [list(read_csv(folder / name)) for name in ("controls.csv", "stress.csv")]
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    seeds = settings["seeds"]
    waveform = settings["waveform_seeds"]
    if len(controls) != 6 * len(seeds) or len(stress) != 468 * len(seeds) + 38 * len(waveform):
        raise ValueError("Unexpected number of benchmark rows")
    for seed in seeds:
        for name in ("reference", "tuned"):

            def select(rows):
                return [r for r in rows if (r["seed"], r["calibration"]) == (seed, name)]

            env = select(controls)
            if sorted((r["environment"], r["trials"]) for r in env) != [
                ("Courier", 5000),
                ("Hallway", 5000),
                ("Office", 2000),
            ]:
                raise ValueError(f"Incomplete controls at {seed}, {name}")
            tests = select(stress)
            count = 234 + (19 if seed in waveform else 0)
            if len(tests) != count or len({(r["axis"], r["value"]) for r in tests}) != count:
                raise ValueError(f"Missing or repeated stress settings at {seed}, {name}")
            for r in tests:
                n = {"hours": 6, "snr_db": 128}.get(r["axis"], 500)
                if (
                    r["trials"] != n
                    or not 0 <= r["accepted"] <= n
                    or r["pauth"] != r["accepted"] / n
                ):
                    raise ValueError(f"Inconsistent trial counts at {seed}, {name}")
    if (folder / "audit.csv").exists() or (folder / "audit-rates.csv").exists():
        check_audit(folder, controls)
    with TemporaryDirectory() as work:
        rebuilt = Path(work)
        report(rebuilt, controls, stress)
        actual = json.loads((rebuilt / "settings.json").read_text(encoding="utf-8"))
        for key in actual:
            if key != "numpy" and actual[key] != settings[key]:
                raise ValueError(f"Unexpected configuration in {key}")
        if (rebuilt / "paired.csv").read_bytes() != (folder / "paired.csv").read_bytes():
            raise ValueError("Paired results differ from per-seed inputs")
    print(f"Verified {len(controls)} control rows and {len(stress)} stress settings in {folder}")


def check_audit(folder, controls):
    audited = list(read_csv(folder / "audit.csv"))
    rates = list(read_csv(folder / "audit-rates.csv"))
    if len(audited) != 3 or {r["environment"] for r in audited} != {"Office", "Hallway", "Courier"}:
        raise ValueError("Incomplete detector audit")
    for row, rate in zip(audited, rates, strict=True):
        env = row["environment"]
        control = next(
            r
            for r in controls
            if r["environment"] == env and r["calibration"] == "tuned" and r["seed"] == row["seed"]
        )
        n = row["trials"]
        if (
            n != control["trials"]
            or rate["environment"] != env
            or rate["positives"] != n
            or rate["negatives"] != n
            or row["model_tar"] != control["tar"]
            or row["model_far"] != control["shuffle_far"]
            or row["sampled_tar"] != rate["tar"]
            or rate["true_accepts"] / n != rate["tar"]
            or row["sampled_far"] != rate["far"]
            or rate["false_accepts"] / n != rate["far"]
        ):
            raise ValueError(f"Inconsistent detector audit in {env}")
        for metric, changes in (("tar", "positive_changes"), ("far", "negative_changes")):
            net = round(n * abs(row["sampled_" + metric] - row["model_" + metric]))
            if not net <= row[changes] <= n or (row[changes] - net) % 2:
                raise ValueError(f"Inconsistent decision changes in {env}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "results" / "benchmark")
    validate(parser.parse_args().folder)
