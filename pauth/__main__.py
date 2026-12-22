"""Command-line interface for the PAuth artifact."""

import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import __version__
from .experiment import demo, profiling, robustness
from .inventory import inventory
from .metrics import evaluate, load_counts, write_csv
from .physical import PROFILE_US, REFERENCE, SLOT_US, TUNED, adler, estimate, geometry, phase_sweep
from .protocol import ALPHABET, WINDOW_US, target
from .validation import controls, repeat


def identity_error(calibration=REFERENCE):
    k = np.array(ALPHABET)
    rho = geometry(k, calibration)
    deviations = []
    for scale in (0.25, 1.0, 3.0, 10.0):
        beat = adler(scale * rho, scale)
        d = np.diff(beat**2, axis=1)
        deviations.append(np.max(np.abs(d[:, 0] / d[:, 1] - target(k))))
    return float(max(deviations))


def report(out, info):
    lines = [
        "# PAuth run",
        "",
        f"Mode **{info['mode']}** · Seed **{info['seed']}** · Python {info['python']} · NumPy {np.__version__}",
        "",
        f"Single triad · **{info['calibration']['name']}** · "
        f"Detuning scale {info['calibration']['scale']} · "
        f"Filter weights {info['calibration']['taps']} · 22.04 ms nominal window",
        "",
        "## Shuffled-observation control",
        "",
        "The negative control pairs a target with an independently shuffled observation. "
        "The rates below describe this simulation.",
        "",
        "| Environment | Positive | Negative | TAR | FAR | EER |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in info["simulation"]:
        eer = "n/a" if r["eer"] is None else f"{r['eer']:.2%}"
        lines.append(
            f"| {r['environment']} | {r['positives']} | {r['negatives']} | "
            f"{r['tar']:.2%} | {r['far']:.2%} | {eer} |"
        )
    lines.extend(
        [
            "",
            "## Matched gate comparison and background control",
            "",
            "The same physical states and starting phases are used for both gates. "
            "Background means independent asynchronous pulses. "
            "The fully exposed FAR only includes intervals with activity across all three slots.",
            "",
            "| Environment | 1 ms TAR | 2 ms TAR | Background FAR | Background EER | Fully exposed FAR |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in info["controls"]:
        cond = row["conditional_far"]
        label = "n/a" if cond is None else f"{cond:.2%}"
        lines.append(
            f"| {row['environment']} | {row['short_tar']:.2%} | {row['tar']:.2%} | "
            f"{row['background_far']:.2%} | {row['background_eer']:.2%} | {label} |"
        )
    lines.extend(
        [
            "",
            "![Signal](simulation/signal.png)",
            "",
            "![Phase](simulation/phase.png)",
            "",
            "![Robustness](simulation/robustness.png)",
            "",
            "![Profiling and ROC](simulation/classification.png)",
            "",
        ]
    )
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def reproduce(out, seed, quick, calibration=REFERENCE):
    from . import charts

    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    sim = out / "simulation"
    events, slots = demo(sim, seed, calibration)
    if [e["tag_next"] for e in events] != [1, 2, 3, 3] or events[-1]["decision"] != "timeout":
        raise RuntimeError("unexpected session transitions")
    summary, curves, checks = controls(rngs[0], sim, quick, calibration)
    profiles = profiling(rngs[1], 40 if quick else 500)
    write_csv(sim / "profiles.csv", profiles)
    inventory_log = [r for n in range(1, 9) for r in inventory(n, rngs[3], calibration)]
    write_csv(sim / "inventory.csv", inventory_log)
    sweep = phase_sweep()
    np.savetxt(
        sim / "phase.csv",
        np.c_[sweep[0], sweep[1], adler(sweep[0], 1.0)],
        delimiter=",",
        header="detuning,integrated,closed_form",
        comments="",
    )
    stress = robustness(rngs[2], quick, calibration=calibration)
    write_csv(sim / "robustness.csv", stress)
    info = dict(
        version=__version__,
        calibration=asdict(calibration),
        python=platform.python_version(),
        numpy=np.__version__,
        matplotlib=charts.matplotlib.__version__,
        seed=seed,
        mode="quick" if quick else "full",
        schedule_bytes=384,
        watchdog_us=WINDOW_US,
        tolerance=0.2,
        slot_us=SLOT_US,
        profile_us=PROFILE_US,
        controls=checks,
        max_sdr_deviation=identity_error(calibration),
        simulation=summary,
    )
    charts.signal_panels(sim, slots, calibration)
    charts.phase_panels(sim, *sweep)
    charts.experiment_panels(sim, stress, profiles, curves)
    report(out, info)
    (out / "summary.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"Completed {info['mode']} run with {sum(r['trials'] for r in checks):,} positive observations "
        f"and two negative controls. See {out / 'report.md'}"
    )


def main():
    parser = argparse.ArgumentParser(prog="python -m pauth")
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("repeat", help="Repeat the fixed model on independent seeds")
    rep.add_argument("--out", type=Path, default=Path("results/repeat"))
    rep.add_argument("--start", type=int, default=101)
    rep.add_argument("--seeds", type=int, default=10)
    rep.add_argument("--waveforms", action="store_true")
    bench = sub.add_parser(
        "benchmark", help="Compare two single-triad calibrations on the same draws"
    )
    bench.add_argument("--out", type=Path, default=Path("results/benchmark"))
    bench.add_argument("--start", type=int, default=3011)
    bench.add_argument("--seeds", type=int, default=10)
    bench.add_argument("--waveform-seeds", type=int, default=3)
    audit = sub.add_parser("audit", help="Check every 2 ms gate against sampled envelope counts")
    audit.add_argument("--out", type=Path, default=Path("results/audit"))
    audit.add_argument("--seed", type=int, default=3011)
    for action in ("reproduce", "demo", "evaluate", "profile"):
        p = sub.add_parser(action)
        if action in ("demo", "reproduce"):
            p.add_argument(
                "--tuned", action="store_true", help="Use the fixed single-triad calibration"
            )
            p.add_argument("--out", type=Path)
        elif action == "evaluate":
            p.add_argument("--out", type=Path, default=Path("results") / action)
        if action in ("evaluate", "profile"):
            p.add_argument("csv", type=Path)
        else:
            p.add_argument("--seed", type=int, default=42)
        if action == "reproduce":
            p.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.command in ("demo", "reproduce"):
        calibration = TUNED if args.tuned else REFERENCE
        target_dir = (
            ("tuned" if args.command == "reproduce" else "demo-tuned")
            if args.tuned
            else args.command
        )
        args.out = args.out or Path("results") / target_dir
    if args.command == "audit":
        from .benchmark import audit_counts

        audit_counts(args.out, args.seed)
    elif args.command == "benchmark":
        from .benchmark import run

        run(args.out, args.start, args.seeds, args.waveform_seeds)
    elif args.command == "reproduce":
        reproduce(args.out, args.seed, args.quick, calibration)
    elif args.command == "repeat":
        repeat(args.out, args.start, args.seeds, args.waveforms)
    elif args.command == "demo":
        events, _ = demo(args.out, args.seed, calibration)
        for event in events:
            print(event["decision"], "tag", event["tag_next"], "reader", event["confirmed"])
    elif args.command == "evaluate":
        rates, _ = evaluate(load_counts(args.csv), args.out)
        print(json.dumps(rates, indent=2))
    else:
        data = np.genfromtxt(args.csv, delimiter=",", names=True)
        state = estimate(data["frequency_hz"], data["magnitude"])
        print(json.dumps(dict(center_hz=state.center, width_hz=state.width)))


if __name__ == "__main__":
    main()
