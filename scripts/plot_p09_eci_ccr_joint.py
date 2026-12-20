"""Render publication figures from the P0.9 statistics."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

CONFIGS = (("slja", "4b"), ("slja", "9b"), ("lexeval", "4b"), ("lexeval", "9b"))
COLORS = {"base": "#555D66", "sft": "#007E87", "grpo": "#A54819"}
LABELS = {"base": "Base", "sft": "SFT", "grpo": "GRPO"}
SHORT = {"slja": "SLJA", "lexeval": "LexEval"}


def display(task):
    dataset, size = task
    return f"{SHORT[dataset]} {size.upper()}"


def read(output, name):
    return pd.read_csv(output / f"{name}.csv")


def panel_label(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", fontweight="bold", pad=8)


def save(fig, output, name):
    fig.savefig(output / f"{name}.pdf")
    fig.savefig(output / f"{name}.png", dpi=320)
    plt.close(fig)


def coordinates(output):
    data = read(output, "base_initial_coordinates").query("milestone == 100")
    fig, axes = plt.subplots(2, 4, figsize=(11.7, 5.8), sharex=True, sharey=True, layout="constrained")
    for i, (task, axes_column) in enumerate(zip(CONFIGS, axes.T)):
        for initial, ax in enumerate(axes_column):
            part = data.loc[data.dataset.eq(task[0]) & data.model_size.eq(task[1]) & data.base_initial.eq(initial)]
            part = part.set_index("method")
            b = part.loc["base"]
            for offset, method in enumerate(("base", "sft", "grpo")):
                row = part.loc[method]
                color = COLORS[method]
                x, y = row.eci_rate * 100, row.ccr_mean
                if method != "base":
                    ax.annotate("", (x, y), (100 * b.eci_rate, b.ccr_mean),
                                arrowprops=dict(arrowstyle="->", color=color, lw=1, alpha=.75, shrinkA=4, shrinkB=4))
                ax.plot(x, y, "o", color=color, ms=4.5, zorder=3)
                ax.annotate(f"{row.delta_gold_mean:+.2f} / {row.strict_accuracy:.0%}",
                            (.03, .97 - offset * .11), xycoords="axes fraction",
                            ha="left", va="top", fontsize=7, color=color)
            ax.text(.97, .04, f"n = {int(b.n)}", transform=ax.transAxes, ha="right", fontsize=7)
            ax.set_xlim(0, 105)
            ax.set_ylim(0, .64)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.grid(alpha=.2)
            if initial == 0:
                panel_label(ax, chr(97 + i), display(task))
            else:
                ax.set_xlabel("ECI (%)")
            if i == 0:
                ax.set_ylabel(f"Base initially {'wrong' if initial == 0 else 'correct'}\nCCR-mean")
    fig.suptitle("Initial correctness defines two distinct ECI–CCR trajectories", fontsize=13, fontweight="bold")
    fig.supxlabel("Labels show mean gold support / strict accuracy (Base, SFT, GRPO)", fontsize=9)
    save(fig, output, "Fig1_base_initial_coordinates")


def decomposition(output):
    data = read(output, "accuracy_decomposition")
    data = data.query("step_to == 100 and eci_path == 'all' and scope == 'all' and comparison == 'base_to_checkpoint'")
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.8), layout="constrained")
    components = (("I", "Initial", "#2B648D"), ("r", "Correction", "#66AB8F"),
                  ("minus_h", "Harm (signed)", "#D39155"), ("F_minus_T", "Readout gap", "#84739D"))
    for ax, denom, letter, title in ((axes[0], "paired_curves", "a", "Same-question curves"),
                                    (axes[1], "strict_full", "b", "All strict outputs")):
        part = data[data.denominator.eq(denom)].set_index(["dataset", "model_size", "method_to"])
        use = components if denom == "paired_curves" else (
            ("legal_gain", "Legal wrong → correct", "#66AB8F"), ("invalid_gain", "Invalid → correct", "#2B648D"),
            ("legal_loss", "Correct → legal wrong", "#D39155"), ("invalid_loss", "Correct → invalid", "#84739D"))
        for i, task in enumerate(CONFIGS):
            for j, method in enumerate(("sft", "grpo")):
                row = part.loc[(*task, method)]
                y = i * 2.55 + j
                left = {True: 0., False: 0.}
                for key, label, color in use:
                    value = row[f"{key}_pp"]
                    positive = value >= 0
                    ax.barh(y, value, left=left[positive], color=color, height=.65,
                            label=label if i == j == 0 else None)
                    left[positive] += value
                ax.plot([row.F_pp_lo, row.F_pp_hi], [y, y], color="#202124", lw=1, zorder=3)
                ax.plot(row.F_pp, y, "o", color="#202124", ms=3.5, zorder=4)
        ax.axvline(0, color=".42", lw=.7, zorder=0)
        ax.set_yticks([i * 2.55 + j for i in range(4) for j in range(2)],
                      [f"{display(task)} {LABELS[m]}" for task in CONFIGS for m in ("sft", "grpo")])
        ax.invert_yaxis()
        ax.set_xlabel("Change from Base (percentage points)")
        ax.legend(fontsize=7, ncol=2, loc="lower right", frameon=False)
        panel_label(ax, letter, title)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.2)
        ax.set_ylim(10.9, -.65)
    fig.suptitle("Initial judgments, answer revision, and strict score gains", fontsize=13, fontweight="bold")
    fig.supxlabel("Dots and whiskers show strict net gains and 95% paired case-bootstrap intervals", fontsize=9)
    save(fig, output, "Fig2_accuracy_accounting")


def associations(output):
    data = read(output, "continuous_associations")
    data = data.query("step_to == 100 and origin in ['training_strict', 'within_readout'] and "
                      "specification in ['mean', 'mean_length_adjusted']")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.1), sharey=True, layout="constrained")
    for i, (origin, title) in enumerate((("training_strict", "Across training, strict answer"),
                                       ("within_readout", "Within trained inference, anchored readout"))):
        for j, (event, direction) in enumerate((("correction", "Wrong → correct"), ("harm", "Correct → wrong"))):
            ax = axes[i, j]
            part = data[data.origin.eq(origin) & data.outcome.eq(event)]
            left, right = (-15, 22) if (i, j) == (1, 0) else (-8, 14)
            for k, task in enumerate(CONFIGS):
                for method, method_offset in (("sft", -.16), ("grpo", .16)):
                    for spec, marker, spec_offset in (("mean", "o", -.05),
                                                      ("mean_length_adjusted", "D", .05)):
                        row = part.loc[part.dataset.eq(task[0]) & part.model_size.eq(task[1]) &
                                       part.method_to.eq(method) & part.specification.eq(spec)].iloc[0]
                        if np.isfinite(row.slope):
                            y = k + method_offset + spec_offset
                            color = COLORS[method]
                            ax.plot(np.clip([row.slope_lo, row.slope_hi], left, right), [y, y],
                                    color=color, lw=1)
                            if row.slope_lo < left:
                                ax.plot(left, y, marker="<", ms=3, color=color, clip_on=False)
                            if row.slope_hi > right:
                                ax.plot(right, y, marker=">", ms=3, color=color, clip_on=False)
                            ax.plot(row.slope, y, marker=marker, ms=4, mew=1, mfc=color if spec == "mean" else "white",
                                    mec=color, zorder=4)
            ax.axvline(0, color=".4", lw=.75)
            ax.set_xlim(left, right)
            ax.set_yticks(range(4), [display(task) for task in CONFIGS])
            ax.set_ylim(3.55, -.55)
            ax.grid(axis="y", alpha=.18)
            panel_label(ax, chr(97 + i * 2 + j), f"{title}\n      {direction}")
            if i == 1:
                ax.set_xlabel("Outcome probability slope (pp per +0.1 ΔCCR-mean)", fontsize=9)
    fig.legend(handles=[*(Line2D([], [], color=COLORS[m], marker="o", ls="", label=LABELS[m])
                          for m in ("sft", "grpo")),
                        Line2D([], [], color=".35", marker="D", mfc="white", ls="", label="Length adjusted")],
               loc="outside lower center", ncol=3, frameon=False)
    save(fig, output, "Fig3_ccr_outcome_associations")


def unchanged_eci(output):
    pairs = pd.read_csv(output / "question_level_pairs.csv", usecols=[
        "comparison", "step_to", "dataset", "model_size", "eci_path", "method_to", "initial_path"
    ]).query("comparison == 'base_to_checkpoint' and step_to == 100")
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.4), sharey=True, layout="constrained")
    states = (("0->0", "Still wrong", "#828893"), ("0->1", "Initial gain", "#007E87"),
              ("1->0", "Initial loss", "#A54819"), ("1->1", "Still correct", "#405C8F"))
    for i, (task, ax) in enumerate(zip(CONFIGS, axes)):
        config = pairs[pairs.dataset.eq(task[0]) & pairs.model_size.eq(task[1])]
        for p, path in enumerate(("0->0", "0->1", "1->0", "1->1")):
            for j, method in enumerate(("sft", "grpo")):
                rows = config[config.eci_path.eq(path) & config.method_to.eq(method)]
                x = p * 2.55 + j
                bottom = 0
                for val, label, color in states:
                    share = rows.initial_path.eq(val).mean() if len(rows) else 0
                    ax.bar(x, share, bottom=bottom, color=color, width=.72, alpha=1 if j == 0 else .67,
                           label=label if i == j == p == 0 else None)
                    bottom += share
                ax.text(x, bottom + .025, str(len(rows)), ha="center", va="bottom", fontsize=7)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, .25, .50, .75, 1.], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xticks([p * 2.55 + .5 for p in range(4)], ["0→0", "0→1", "1→0", "1→1"])
        ax.set_xlabel("ECI path (SFT / GRPO)")
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        panel_label(ax, chr(97 + i), display(task))
    axes[0].set_ylabel("Share within ECI path")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("ECI paths contain different initial-judgment changes", fontsize=13, fontweight="bold")
    save(fig, output, "Fig4_eci_migration_and_initial_judgment")


def plot_all(output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "savefig.facecolor": "white"})
    coordinates(output)
    decomposition(output)
    associations(output)
    unchanged_eci(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    plot_all(parser.parse_args().output)
