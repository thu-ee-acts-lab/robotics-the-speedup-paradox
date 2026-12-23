"""Render measured responses alongside predictions frozen before validation."""

import math


def frozen_plot_data(frozen, task):
    if task not in frozen.get("plot_data", {}):
        raise ValueError(
            "Frozen plot data is missing; do not recompute predictions after validation"
        )
    return frozen["plot_data"][task]


def make_plots(output, study, frozen, cells):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    colors = {
        "local_ada": "#0072B2",
        "rtx3090": "#009E73",
        "agx15": "#D55E00",
        "agx30": "#E69F00",
    }
    names = {
        "local_ada": "RTX 6000 Ada",
        "rtx3090": "RTX 3090",
        "agx15": "AGX Orin 15W",
        "agx30": "AGX Orin 30W",
    }

    def observations(axis, x, selected, color, label=None, hollow=False):
        mean = np.array([row["success_rate"] for row in selected])
        low = np.array([row["ci95_low"] for row in selected])
        high = np.array([row["ci95_high"] for row in selected])
        axis.errorbar(
            x,
            mean * 100,
            yerr=np.maximum(0, np.array([mean - low, high - mean]) * 100),
            fmt="o",
            markersize=4,
            color=color,
            mfc="white" if hollow else color,
            capsize=2,
            label=label,
            zorder=4,
        )

    with plt.rc_context(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "pdf.fonttype": 42,
        }
    ):
        for task in study["tasks"]:
            model = frozen["task_models"][task]
            plot_data = frozen_plot_data(frozen, task)
            fine_grid = plot_data["sampling_steps"]
            quality = sorted(
                (
                    row
                    for row in cells
                    if row["task"] == task and row["role"] == "quality"
                ),
                key=lambda r: r["sampling_steps"],
            )
            for mode in plot_data["modes"]:
                fig, panels = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
                latency_ax, quality_ax, delay_ax, mapped_ax = panels.flat
                for hardware, values in study["hardware_profiles"].items():
                    x = sorted(int(n) for n in values)
                    y = [values[str(n)] for n in x]
                    latency_ax.plot(
                        x,
                        y,
                        "o-",
                        color=colors[hardware],
                        label=names[hardware],
                        markersize=4,
                    )
                latency_ax.set(
                    title="(1a) Historical hardware latency",
                    xlabel="Sampling steps s",
                    ylabel="Complete policy latency (ms)",
                    xticks=range(1, 6),
                )
                latency_ax.legend(fontsize=8)
                observations(
                    quality_ax,
                    range(1, 6),
                    quality,
                    "#333333",
                    "Observed, 95% Wilson CI",
                )
                quality_ax.plot(
                    fine_grid,
                    100 * np.asarray(plot_data["quality_success"]),
                    color="#333333",
                    label=model.get("quality_model", {}).get(
                        "kind", "Quality interpolation"
                    ),
                )
                quality_ax.set(
                    title="(1b) Zero-delay quality",
                    xlabel="Sampling steps s",
                    ylabel="Success (%)",
                    xticks=range(1, 6),
                    ylim=(-2, 103),
                )
                quality_ax.legend(fontsize=8)
                calibration = sorted(
                    (
                        row
                        for row in cells
                        if row["task"] == task
                        and row["role"] == "calibration"
                        and row["mode"] == mode
                    ),
                    key=lambda r: r["requested_latency_ms"],
                )
                observations(
                    delay_ax,
                    [row["requested_latency_ms"] for row in calibration],
                    calibration,
                    "#333333",
                    "Calibration observations",
                )
                curves = plot_data["modes"][mode]
                delays = curves["requested_delays_ms"]
                delay_ax.plot(
                    delays,
                    100 * np.asarray(curves["delay_success"]),
                    color="#882255",
                    label=model["delay_models"][mode]["kind"],
                )
                delay_ax.set(
                    title=f"(1c) Delay response at s=5 ({mode})",
                    xlabel="Requested injected delay (ms)",
                    ylabel="Success (%)",
                    ylim=(-2, 103),
                )
                delay_ax.legend(fontsize=8)
                for hardware, values in study["hardware_profiles"].items():
                    mapped_ax.plot(
                        fine_grid,
                        100 * np.asarray(curves["hardware_success"][hardware]),
                        color=colors[hardware],
                        label=names[hardware],
                    )
                    observed = sorted(
                        (
                            row
                            for row in cells
                            if row["task"] == task
                            and row["mode"] == mode
                            and row["hardware"] == hardware
                            and row["role"] == "validation"
                        ),
                        key=lambda r: r["sampling_steps"],
                    )
                    for overlap in (False, True):
                        subset = [
                            row
                            for row in observed
                            if row["calibration_overlap"] == overlap
                        ]
                        if subset:
                            observations(
                                mapped_ax,
                                [row["sampling_steps"] for row in subset],
                                subset,
                                colors[hardware],
                                hollow=overlap,
                            )
                mapped_ax.set(
                    title="(2) Frozen predictions and observed outcomes",
                    xlabel="Sampling steps s",
                    ylabel="Success (%)",
                    xticks=range(1, 6),
                    ylim=(-2, 103),
                )
                mapped_ax.legend(fontsize=8, loc="best")
                fig.suptitle(
                    f"{task} | {mode} delay replay | {study['episodes_per_cell']} paired seeds per cell\nNative physics: 60 Hz; control: 30 Hz; original JAX FP32 policy",
                    fontsize=14,
                )
                fig.supxlabel(
                    "Curves: calibrated predictions. Filled points: held-out conditions. Hollow points: reused calibration.\nHistorical Torch FP16 latencies define replay scenarios; fit/profile uncertainty is not included in the observation error bars.",
                    fontsize=9,
                )
                stem = output / f"{task}-{mode}-four-panel"
                fig.savefig(stem.with_suffix(".png"), dpi=180)
                fig.savefig(stem.with_suffix(".pdf"))
                plt.close(fig)


def plot_quality(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figure, axes = plt.subplots(
        math.ceil(len(report["levels"]) / 4),
        4,
        figsize=(14, 3 * math.ceil(len(report["levels"]) / 4)),
        squeeze=False,
    )
    for ax, task in zip(axes.flat, report["levels"]):
        cells = sorted(
            [r for r in report["cells"] if r["task"] == task],
            key=lambda r: r["sampling_steps"],
        )
        if cells:
            x = [r["sampling_steps"] for r in cells]
            y = np.array([r["success_rate"] for r in cells])
            ax.errorbar(
                x,
                y,
                yerr=np.array(
                    [
                        y - [r["ci95_low"] for r in cells],
                        [r["ci95_high"] for r in cells] - y,
                    ]
                ).clip(0),
                fmt="o-",
                capsize=3,
                color="#276e9c",
            )
        ax.set(
            title=task,
            xlabel="Sampling steps s",
            ylabel="Task success rate",
            ylim=(-0.03, 1.03),
            xticks=report["sampling_steps"],
        )
        ax.grid(alpha=0.2)
    for ax in list(axes.flat)[len(report["levels"]) :]:
        ax.set_visible(False)
    figure.suptitle(
        "Native KINETIX: sampling steps vs task success\nZero injected delay; 95% Wilson intervals"
        + (" [PARTIAL]" if not report["complete"] else "")
    )
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"task_success_vs_sampling_steps.{suffix}", dpi=180)
    plt.close(figure)
    if report["macro"]:
        figure, ax = plt.subplots(figsize=(7, 4.5))
        rows = report["macro"]
        y = np.array([r["success_rate"] for r in rows])
        ax.errorbar(
            [r["sampling_steps"] for r in rows],
            y,
            yerr=np.array(
                [y - [r["ci95_low"] for r in rows], [r["ci95_high"] for r in rows] - y]
            ).clip(0),
            fmt="o-",
            capsize=4,
            color="#276e9c",
        )
        ax.set(
            title=f"Native KINETIX: equal-weight mean over {len(report['levels'])} tasks",
            xlabel="Sampling steps s",
            ylabel="Mean task success rate",
            xticks=report["sampling_steps"],
            ylim=(0, 1),
        )
        ax.grid(alpha=0.2)
        figure.text(
            0.5,
            0.01,
            "Zero delay; 95% shared-seed-block bootstrap over fixed tasks",
            ha="center",
            fontsize=9,
        )
        figure.tight_layout(rect=(0, 0.035, 1, 1))
        for suffix in ("png", "pdf"):
            figure.savefig(
                output / f"macro_success_vs_sampling_steps.{suffix}", dpi=180
            )
        plt.close(figure)
