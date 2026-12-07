"""Figures of the meta-evaluation for the paper, from the metrics `analysis.metrics` writes.

python -m analysis.figures --metrics $DATA_ROOT/predict/metrics.parquet --out $DATA_ROOT/predict/figures

Writes, as PNG and PDF:
- by_budget: Kendall tau with agents held out one at a time (S1) and one base model at a time (S2), the share of
  variant pairs whose better agent is picked (S3), and the mean absolute error (S1), each against the budget share,
  one line per method, with 95% intervals as bands. A dashed line marks two full evaluations of the same agent
  compared with each other (seed to seed), the most a cheap method can be expected to reach.
- by_length: Kendall tau (S1) and pair accuracy (S3) at one budget, against the gold-path length band of the tasks.
- by_gap: at one budget, the share of agent pairs put in the right order (S1 predictions) against the true difference
  between the two agents' scores, as in Yauney et al. (2026, figure 2); where a line first reaches the dotted 0.8 line
  is the method's smallest reliable gap.

Each method keeps one color and one marker in every figure, and every line is labeled at its end, so no line is told
apart by color alone. The metrics table itself is the figures' table view.
"""

import argparse
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core import store

# fixed per method, in this order, never reassigned when a method is missing (checked with the dataviz palette
# validator: light surface, adjacent pairs; four colors are below 3:1 contrast, hence the end labels and markers)
STYLE = {
    "B1": ("#257de0", "o"),
    "B2": ("#f47230", "s"),
    "B3": ("#00b894", "^"),
    "B3-PACE": ("#f2a600", "D"),
    "probes": ("#ee7fac", "v"),
    "probes + B2": ("#008a17", "P"),
}
FLOOR = "seed-to-seed"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PANELS = [
    ("S1", "kendall_tau", "Kendall tau, one agent held out (S1)"),
    ("S2", "kendall_tau", "Kendall tau, one base model held out (S2)"),
    ("S3", "pair_accuracy", "Better variant picked (S3)"),
    ("S1", "mae", "Mean absolute error (S1)"),
]
ALL = "all tasks"


def style_axes(ax, title: str) -> None:
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8)


def label_ends(ax, ends: list[tuple[float, float, str]], x_text: float) -> None:
    """Name each line at its last point, nudged apart so the names do not overlap."""
    if not ends:
        return
    low, high = ax.get_ylim()
    gap = 0.05 * (high - low)
    ends = sorted(ends, key=lambda e: e[1])
    # names closer than `gap` form a cluster, spread `gap` apart and centred on their lines' mean end value
    clusters = [[ends[0]]]
    for end in ends[1:]:
        if end[1] - clusters[-1][-1][1] < gap:
            clusters[-1].append(end)
        else:
            clusters.append([end])
    placed = []
    for cluster in clusters:
        centre = sum(y for _, y, _ in cluster) / len(cluster)
        first = centre - gap * (len(cluster) - 1) / 2
        placed += [(first + k * gap, name) for k, (_, _, name) in enumerate(cluster)]
    for k in range(1, len(placed)):  # clusters pushed together by centring are moved apart again
        if placed[k][0] < placed[k - 1][0] + gap:
            placed[k] = (placed[k - 1][0] + gap, placed[k][1])
    for y_text, name in placed:
        ax.annotate(
            name,
            (x_text, y_text),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK,
            annotation_clip=False,
        )


def value(rows, method, beta, target, split, measure):
    r = next(
        (
            r
            for r in rows
            if (r["method"], r["beta"], r["target"], r["split"], r["measure"]) == (method, beta, target, split, measure)
        ),
        None,
    )
    if r is None or r["value"] is None or (isinstance(r["value"], float) and math.isnan(r["value"])):
        return None
    return r


def methods_in(rows) -> list[str]:
    present = {r["method"] for r in rows}
    return [m for m in STYLE if m in present] + sorted(present - set(STYLE) - {FLOOR})


def by_budget(rows: list[dict], target: str = ALL):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    betas = sorted({r["beta"] for r in rows if r["beta"] is not None})
    for ax, (split, measure, title) in zip(axes.flat, PANELS, strict=True):
        style_axes(ax, title)
        ends = []
        for method in methods_in(rows):
            color, marker = STYLE.get(method, (INK_2, "x"))
            points = [(b, value(rows, method, b, target, split, measure)) for b in betas]
            points = [(100 * b, r) for b, r in points if r is not None]
            if not points:
                continue
            xs = [x for x, _ in points]
            ax.plot(
                xs,
                [r["value"] for _, r in points],
                color=color,
                marker=marker,
                markersize=5,
                linewidth=1.5,
                label=method,
            )
            if all(r["ci_low"] is not None for _, r in points):
                ax.fill_between(
                    xs,
                    [r["ci_low"] for _, r in points],
                    [r["ci_high"] for _, r in points],
                    color=color,
                    alpha=0.12,
                    linewidth=0,
                )
            ends.append((xs[-1], points[-1][1]["value"], method))
        floor = value(rows, FLOOR, None, target, split, measure)
        if floor is not None:
            ax.axhline(floor["value"], color=INK_2, linestyle="--", linewidth=1)
            ax.annotate(
                "two full runs (seed to seed)",
                (0.01, floor["value"]),
                xycoords=("axes fraction", "data"),
                xytext=(0, 3),
                textcoords="offset points",
                fontsize=7,
                color=INK_2,
            )
        ax.set_xscale("log")
        ax.set_xticks([100 * b for b in betas], [f"{100 * b:g}%" for b in betas])
        ax.minorticks_off()
        ax.set_xlabel("budget, share of a full long evaluation's tokens", color=INK_2, fontsize=8)
        if measure in ("kendall_tau", "pair_accuracy"):
            ax.set_ylim(0 if measure == "pair_accuracy" else min(-0.2, ax.get_ylim()[0]), 1.05)
        label_ends(ax, ends, max(100 * b for b in betas))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, fontsize=9)
    fig.suptitle(f"Cheap methods against the long-task score ({target})", color=INK, fontsize=11, x=0.01, ha="left")
    return fig


def by_length(rows: list[dict], beta: float):
    bands = sorted(
        {r["target"] for r in rows if r["target"] != ALL}, key=lambda t: int(t.split()[1].split("-")[0].rstrip("+"))
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for ax, (split, measure, title) in zip(axes, [PANELS[0], PANELS[2]], strict=True):
        style_axes(ax, f"{title}, budget {100 * beta:g}%")
        ends = []
        for method in methods_in(rows):
            color, marker = STYLE.get(method, (INK_2, "x"))
            points = [(k, value(rows, method, beta, band, split, measure)) for k, band in enumerate(bands)]
            points = [(k, r) for k, r in points if r is not None]
            if not points:
                continue
            ax.plot(
                [k for k, _ in points],
                [r["value"] for _, r in points],
                color=color,
                marker=marker,
                markersize=5,
                linewidth=1.5,
                label=method,
            )
            ends.append((points[-1][0], points[-1][1]["value"], method))
        ax.set_xticks(range(len(bands)), [b.replace("gold ", "") + " steps" for b in bands])
        ax.set_xlabel("gold-path length of the long tasks", color=INK_2, fontsize=8)
        ax.set_ylim(0 if measure == "pair_accuracy" else min(-0.2, ax.get_ylim()[0]), 1.05)
        label_ends(ax, ends, len(bands) - 1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, fontsize=9)
    return fig


def by_gap(rows: list[dict], beta: float, target: str = ALL):
    fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    style_axes(ax, f"Pairs ordered correctly, by true score gap (S1), budget {100 * beta:g}%")
    for method in [*methods_in(rows), FLOOR]:
        b = None if method == FLOOR else beta
        points = sorted(
            (r["gap"], r["value"])
            for r in rows
            if (r["method"], r["beta"], r["target"], r["split"], r["measure"]) == (method, b, target, "S1", "agreement")
        )
        if not points:
            continue
        color, marker = STYLE.get(method, (INK_2, "x"))
        dashes = (4, 2) if method == FLOOR else ()
        name = "two full runs (seed to seed)" if method == FLOOR else method
        ax.plot(
            [g for g, _ in points],
            [v for _, v in points],
            color=color,
            marker=marker,
            markersize=4,
            linewidth=1.5,
            dashes=dashes,
            label=name,
        )
    ax.axhline(0.8, color=INK_2, linestyle=":", linewidth=1)
    ax.set_xlabel("true difference between the two agents' long-task scores", color=INK_2, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True, help="metrics Parquet file from analysis.metrics")
    ap.add_argument("--out", required=True, help="folder for the figures")
    ap.add_argument("--beta", type=float, default=0.05, help="budget share of the by-length and by-gap figures")
    args = ap.parse_args()
    rows = store.read_parquet(args.metrics)
    os.makedirs(args.out, exist_ok=True)
    figs = (
        ("by_budget", by_budget(rows)),
        ("by_length", by_length(rows, args.beta)),
        ("by_gap", by_gap(rows, args.beta)),
    )
    for name, fig in figs:
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(args.out, f"{name}.{ext}"), dpi=200)
        plt.close(fig)
        print(f"wrote {name}.png and {name}.pdf to {args.out}")


if __name__ == "__main__":
    main()
