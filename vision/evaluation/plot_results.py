#!/usr/bin/env python3
"""Plot grounding metrics from a saved evaluation."""

import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


def plot_results(metrics, output):
    methods = metrics["methods"]
    names = [name.replace("_", " ") for name in methods]
    rows = [method["overall"] for method in methods.values()]
    charts = [
        ("F1 score", [row["f1"] for row in rows], True, "#2563a0"),
        ("False positives on negative queries", [row["negative_false_positive_rate"] for row in rows],
         True, "#b55b24"),
        ("3D localization within 15 cm", [row["localization_success"]["15cm"] for row in rows],
         True, "#287b62"),
        ("Mean inference latency", [row["latency_mean_ms"] / 1000
                                    if row["latency_mean_ms"] is not None else None for row in rows],
         False, "#7355a5"),
    ]

    figure = Figure(figsize=(12, max(5.5, len(names) * 0.9)), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(f"Florence-2 evaluation · {metrics['queries']} queries", fontsize=16)
    for axis, (title, values, percentage, color) in zip(figure.subplots(2, 2).flat, charts):
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_yticks(range(len(names)), names)
        axis.set_ylim(len(names) - 0.5, -0.5)
        maximum = max((value for value in values if value is not None), default=0)
        axis.set_xlim(0, 1.16 if percentage else max(1, maximum * 1.2))
        if percentage:
            axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
            axis.xaxis.set_major_formatter(PercentFormatter(1))
        else:
            axis.set_xlabel("Seconds")
        axis.grid(axis="x", alpha=0.18)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
        for index, value in enumerate(values):
            if value is None:
                axis.annotate("N/A", (0, index), xytext=(5, 0), textcoords="offset points",
                              va="center", color="#666666", fontsize=9)
                continue
            axis.barh(index, value, color=color, height=0.6)
            label = f"{value:.1%}" if percentage else f"{value:.2f} s"
            axis.annotate(label, (value, index), xytext=(4, 0), textcoords="offset points",
                          va="center", fontsize=9)
    figure.savefig(output, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parent / "results/evaluation_v1/metrics.json"
    parser.add_argument("metrics", type=Path, nargs="?", default=default)
    args = parser.parse_args()
    output = args.metrics.with_name("comparison.png")
    plot_results(json.loads(args.metrics.read_text()), output)
    print(output)


if __name__ == "__main__":
    main()
