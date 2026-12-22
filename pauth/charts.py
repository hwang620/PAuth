"""Headless figures. Every page carries its data category."""

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt

from .physical import FS, GAP_US, REFERENCE, SLOT_US, adler, geometry
from .protocol import target

TEAL, GOLD, BLUE, GRAY = "#00796b", "#c65524", "#375d9d", "#687786"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.labelcolor": "#35465b",
        "axes.edgecolor": "#a4b2bf",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=[TEAL, GOLD, BLUE, GRAY, "#934097", "#a48318"]),
    }
)


def grid(n, m, title, kind):
    fig, panels = plt.subplots(
        n, m, figsize=(4.2 * m, 3.05 * n + 0.45), squeeze=False, layout="constrained"
    )
    fig.suptitle(
        f"PAuth    /    {title}       ·       {kind}",
        fontweight="bold",
        color="#102f48",
        fontsize=13,
    )
    for ax in panels.flat:
        ax.grid(True, color="#e0e8ee", lw=0.6)
        ax.set_axisbelow(True)
    return fig, panels.ravel()


def save(fig, path):
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)


def line(ax, x, y, title, xlabel, ylabel, **kwargs):
    ax.plot(x, y, **kwargs)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)


def signal_panels(out, slots, calibration=REFERENCE):
    fig, a = grid(2, 3, "One authentication window", "simulation")
    s = slots[0]
    line(
        a[0],
        (s["sweep_hz"] - s["center_hz"]) / 1e3,
        s["reflection"],
        "Reflection sweep",
        "Offset (kHz)",
        "Magnitude",
    )
    for x in (-1, 1):
        a[0].axvline(x * s["width_hz"] / 1e3, color=GOLD, ls="--")
    t = np.arange(320) / FS * 1e6
    line(a[1], t, s["envelope"][:320], "First slot", "Time (µs)", "Envelope (a.u.)")
    a[1].step(t, s["pulses"][:320].astype(int) * 0.28, color=GOLD, where="post")
    x = np.linspace(0, 2.5, 700)
    line(a[2], x, adler(x, 1.0), "Locking and pulling", "Normalized detuning", "Normalized beat")
    a[2].axvline(1, ls="--", color=GOLD)
    for i, slot in enumerate(slots):
        x = i * (SLOT_US + GAP_US) / 1000
        a[3].hlines(slot["tone_hz"] / 1e6, x, x + SLOT_US / 1000, color=TEAL, lw=4)
    a[3].set(title="Sequential placement", xlabel="Time (ms)", ylabel="Tone (MHz)")
    a[3].ticklabel_format(useOffset=False)
    bars = a[4].bar(
        ["First", "Second", "Third"], [s["count"] for s in slots], color=TEAL, width=0.54
    )
    a[4].bar_label(bars, padding=2)
    a[4].margins(y=0.15)
    a[4].set(title="Rising edges", ylabel="Count")
    k = np.geomspace(0.05, 20, 100)
    a[5].loglog(k, target(k), label="Closed form")
    b = adler(geometry(k, calibration), 1.0)
    d = np.diff(b**2, axis=1)
    a[5].scatter(k[::7], (d[:, 0] / d[:, 1])[::7], facecolor="white", edgecolor=GOLD, label="Adler")
    a[5].set(title="Scale cancellation", xlabel="Spacing ratio", ylabel="SDR")
    a[5].legend()
    save(fig, out / "signal.png")


def phase_panels(out, x, rate, bins, spectrum):
    fig, a = grid(1, 2, "Adler phase dynamics", "simulation")
    line(
        a[0],
        x,
        adler(x, 1.0),
        "Mean beat",
        "Normalized detuning",
        "Normalized beat",
        label="Closed form",
    )
    a[0].scatter(x[::8], rate[::8], s=15, color=GOLD, label="Phase integration")
    a[0].legend()
    a[1].grid(False)
    mesh = a[1].pcolormesh(
        x,
        bins[:340],
        spectrum[:340],
        shading="nearest",
        cmap="magma",
        vmin=-72,
        vmax=0,
        rasterized=True,
    )
    a[1].set(
        title="Baseband sidebands", xlabel="Normalized detuning", ylabel="Normalized frequency"
    )
    fig.colorbar(mesh, ax=a[1], label="Relative amplitude (dB)")
    save(fig, out / "phase.png")


def experiment_panels(out, stress, profile, curves):
    fig, axes = grid(3, 3, "Robustness", "simulation")
    for ax, field, title in zip(
        axes,
        (
            "hallway_m",
            "courier_m",
            "snr_db",
            "speed_mps",
            "tag",
            "bias_mv",
            "temp_c",
            "hours",
            "concurrent",
        ),
        (
            "Hallway (m)",
            "Courier Station (m)",
            "SNR (dB)",
            "Speed (m/s)",
            "Tag number",
            "Bias (mV)",
            "Temperature (°C)",
            "Elapsed time (hours)",
            "Concurrent tags",
        ),
    ):
        group = [r for r in stress if r["axis"] == field]
        x = [r["value"] for r in group]
        for series, name, color in [
            ("pauth", "PAuth", TEAL),
            ("absolute", "Absolute (10%)", GRAY),
            ("absolute_3pct", "Absolute (3%)", "#b38a62"),
            ("common", "Common scale", GOLD),
        ]:
            if group[0][series] is None or (field == "courier_m" and series.startswith("absolute")):
                continue
            ax.plot(
                x,
                [100 * r[series] for r in group],
                color=color,
                label=name,
                ls="--" if series == "absolute_3pct" else "-",
                marker="." if len(group) < 30 else None,
                lw=1.6,
            )
        ax.set(title=title, ylim=(-4, 105), ylabel="Accepted (%)")
        if field in ("hallway_m", "courier_m"):
            ax.legend(loc="best")
    save(fig, out / "robustness.png")
    fig, a = grid(1, 3, "Profiling and classification", "simulation")
    for env in ("Hallway", "Office", "Courier"):
        for ax, key, title in zip(
            a, ("center_error_khz", "width_error_khz"), ("Center frequency", "Locking half-width")
        ):
            err = sorted(r[key] for r in profile if r["environment"] == env)
            line(
                ax,
                err,
                np.arange(1, len(err) + 1) / len(err),
                title,
                "Absolute error (kHz)",
                "ECDF",
                label=env,
                drawstyle="steps-post",
            )
        values = [v for v in curves if v["environment"] == env]
        line(
            a[2],
            [v["far"] for v in values],
            [v["tar"] for v in values],
            "ROC on paired controls",
            "False acceptance rate",
            "True acceptance rate",
            label=env,
        )
    a[0].legend()
    a[2].legend(loc="lower right")
    save(fig, out / "classification.png")
