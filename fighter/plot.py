"""Plot the diary's development match outcomes without mixing robot variants."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(manifest, output):
    groups = {}
    for entry in json.loads(manifest.read_text())["entries"]:
        if not entry.get("evaluation") or not entry.get("plot_label"):
            continue
        report = json.loads((manifest.parent / entry["evaluation"]).read_text())
        result = report["summary"][entry["policy"]].get("scripted")
        if result is None:
            continue
        groups.setdefault(entry["stage"].split(" · ")[0], []).append(
            (entry["plot_label"], result)
        )
    if not groups:
        return
    columns = min(len(groups), 2) if len(groups) > 3 else len(groups)
    row_count = (len(groups) + columns - 1) // columns
    fig, axes = plt.subplots(
        row_count, columns, figsize=(11, 3.8 * row_count), sharey=True, squeeze=False
    )
    for ax, (name, rows) in zip(axes.flat, groups.items()):
        bottom = np.zeros(len(rows))
        x = np.arange(len(rows))
        for field, color, label in [
            ("wins", "#258c7e", "Win"),
            ("draws", "#bdc8d2", "Draw"),
            ("losses", "#c86968", "Loss"),
        ]:
            values = np.array(
                [
                    r[field] / sum(r[k] for k in ["wins", "draws", "losses"]) * 100
                    for _, r in rows
                ]
            )
            ax.bar(x, values, bottom=bottom, color=color, label=label, width=0.65)
            bottom += values
        ax.set_title(name, loc="left", fontsize=12)
        ax.set_xticks(x, [label for label, _ in rows], rotation=20, ha="right")
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Development matches (%)")
    for ax in list(axes.flat)[len(groups) :]:
        fig.delaxes(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", frameon=False)
    fig.subplots_adjust(
        top=0.9 if row_count > 1 else 0.8,
        bottom=0.12 if row_count > 1 else 0.22,
        wspace=0.2,
        hspace=0.6,
    )
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    if output.suffix == ".svg":
        output.write_text(
            "\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n"
        )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    plot(a.manifest, a.output)
