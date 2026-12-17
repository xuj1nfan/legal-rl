"""Render the five P0.6–P0.8 figures from the exported statistics."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch

TASKS = (("slja", "4b"), ("slja", "9b"), ("lexeval", "4b"), ("lexeval", "9b"))
GROUPS = ("Q1", "Q2", "Q3", "Q4", "Missing")
METHODS = ("sft", "grpo", "dpo")
STEPS = (25, 50, 100)
MAIN = "anchored_strict"
TASK_NAMES = ("SLJA 4B", "SLJA 9B", "LexEval 4B", "LexEval 9B")
GROUP_COLORS = ("#3674a4", "#619ca8", "#e49859", "#b16a80", "#c6c8cc")
METHOD_COLORS = {"sft": "#22678d", "grpo": "#bb6240", "dpo": "#716686"}
MISSING = "#e9eaec"


def config(table, task):
    return table[table.dataset.eq(task[0]) & table.model_size.eq(task[1])]


def primary(data, table):
    values = data[table]
    return values[values.protocol.eq(MAIN)]


def save(fig, output, name):
    for ext in ("pdf", "png"):
        fig.savefig(output / f"{name}.{ext}", dpi=240, facecolor="white", bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def base_quadrants(data):
    fig, ax = plt.subplots(figsize=(8.1, 3.1), layout="constrained")
    table = primary(data, "p06_base_quadrants")
    left = np.zeros(len(TASKS))
    for group, color in zip(GROUPS, GROUP_COLORS):
        counts = [int(config(table, t).set_index("base_group").at[group, "n"]) for t in TASKS]
        share = np.array(counts) / 8
        ax.barh(TASK_NAMES, share, left=left, label=group, color=color, edgecolor="white", height=.65)
        for i, width in enumerate(share):
            if width >= 5:
                ax.text(left[i] + width / 2, i, str(counts[i]), va="center", ha="center",
                        color="white" if group in ("Q1", "Q2", "Q4") else "#262626")
        left += share
    ax.set(xlim=(0, 100), xlabel="Share of the 800 test questions (%)")
    ax.invert_yaxis()
    ax.legend(ncols=5, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.02))
    return fig


def heatmap(ax, values, labels, cmap, **kwargs):
    palette = plt.get_cmap(cmap).with_extremes(bad=MISSING)
    image = ax.imshow(values, cmap=palette, aspect="auto", **kwargs)
    for i, j in np.ndindex(values.shape):
        value = values[i, j]
        rgba = palette(image.norm(value)) if np.isfinite(value) else palette.get_bad()
        color = "white" if np.dot(rgba[:3], [.2126, .7152, .0722]) < .50 else "#202124"
        ax.text(j, i, labels[i, j], va="center", ha="center", fontsize=7.5, color=color)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def fixed_gains(data):
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 6.1), layout="constrained")
    table = primary(data, "p06_fixed_group_gains")
    gain = table.loc[table.base_group.isin(GROUPS), "gain_pp"]
    norm = TwoSlopeNorm(vmin=gain.min(), vcenter=0, vmax=gain.max())
    columns = [(m, step) for m in METHODS for step in STEPS]
    for ax, task, name in zip(axes.flat, TASKS, TASK_NAMES):
        rows = config(table, task).set_index(["base_group", "method", "milestone"])
        values = np.array([[rows.at[(q, m, step), "gain_pp"] for m, step in columns] for q in GROUPS])
        labels = np.array([[f"{x:+.1f}" if np.isfinite(x) else "NA" for x in line] for line in values])
        image = heatmap(ax, values, labels, "PuOr", norm=norm)
        ax.set_xticks(range(len(columns)), [f"{s}%" for _, s in columns])
        ax.set_yticks(range(len(GROUPS)), [f"{q} ({rows.at[(q, 'sft', 25), 'n']})" for q in GROUPS])
        for i, method in enumerate(METHODS):
            label = method.upper() if method != "dpo" else "DPO (supp.)"
            ax.text(i * 3 + 1, 1.025, label, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8)
        for x in (2.5, 5.5):
            ax.axvline(x, lw=1.5, color="white")
        ax.set_xlabel("Checkpoint")
        ax.set_title(name, loc="left", weight="bold", pad=20)
    bar = fig.colorbar(image, ax=axes, shrink=.88, pad=.02)
    bar.set_label("Strict accuracy gain (pp)")
    return fig


def transitions(data):
    fig, axes = plt.subplots(2, 4, figsize=(13.8, 6.8), layout="constrained")
    table = primary(data, "p07_transition_rates").query("from_step == 0 and to_step == 100")
    for col, (task, name) in enumerate(zip(TASKS, TASK_NAMES)):
        for row, method in enumerate(("sft", "grpo")):
            ax = axes[row, col]
            rows = config(table, task).query("method == @method").set_index(["from_group", "to_group"])
            values = np.array([[rows.at[(a, b), "transition_rate"] for b in GROUPS] for a in GROUPS])
            labels = np.array([[f"{values[i,j]:.0%}\n{rows.at[(a, b), 'n']}" if np.isfinite(values[i,j]) else "NA"
                                for j, b in enumerate(GROUPS)] for i, a in enumerate(GROUPS)])
            image = heatmap(ax, values, labels, "Blues", vmin=0, vmax=1)
            ax.set_xticks(range(len(GROUPS)), GROUPS, rotation=32, ha="right")
            ax.set_yticks(range(len(GROUPS)), GROUPS if col == 0 else [])
            ax.set_title(f"{name} · {method.upper()}")
            if row == 1:
                ax.set_xlabel("100% quadrant")
            if col == 0:
                ax.set_ylabel("Base quadrant")
    bar = fig.colorbar(image, ax=axes, shrink=.78, pad=.015)
    bar.set_label("Share within Base quadrant")
    return fig


def q4_trajectories(data):
    fig, axes = plt.subplots(4, 4, figsize=(11.8, 8.3), layout="constrained", sharex=True)
    table = primary(data, "p07_q4_trajectories").query("from_group == 'Q4'")
    metrics = [("accuracy", "Strict accuracy (%)", 100), ("ccr_mean_mean", "CCR-mean", 1),
               ("reasoning_tokens_mean", "Reasoning tokens", 1), ("target_rate", "Share in Q2 (%)", 100)]
    for i, (task, title) in enumerate(zip(TASKS, TASK_NAMES)):
        panel = config(table, task)
        base = panel.query("method == 'base'")
        for j, (metric, label, scale) in enumerate(metrics):
            ax = axes[i, j]
            for method, color in METHOD_COLORS.items():
                trained = panel.query("method == @method").sort_values("milestone")
                rows = [base, trained]
                x = np.concatenate([r.milestone for r in rows])
                y = scale * np.concatenate([r[metric] for r in rows])
                lo, hi = (scale * np.concatenate([r[f"{metric}_{bound}"] for r in rows]) for bound in ("lo", "hi"))
                ax.plot(x, y, marker="o", ms=3, lw=1.3, color=color)
                ax.fill_between(x, lo, hi, color=color, alpha=.09, linewidth=0)
            ax.set_xticks([0, *STEPS])
            if j in (0, 3):
                ax.set_ylim(-3, 103)
            if j == 0:
                ax.set_ylabel(f"{title}\nN = {int(base.n.iloc[0])}")
            if i == 0:
                ax.set_title(label)
            if i == len(TASKS) - 1:
                ax.set_xlabel("Training progress (%)")
    fig.legend(handles=[Patch(color=c, label=m.upper() if m != "dpo" else "DPO (supp.)")
                        for m, c in METHOD_COLORS.items()],
               loc="outside upper center", ncols=3, frameon=False)
    return fig


def length_controls(data):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.2), layout="constrained", sharex=True)
    table = data["p08_length_controls"].query("scope == 'all'")
    selections = [("unrestricted", None), ("adjusted_ols", None), ("length_ratio_subset", .7),
                  ("length_ratio_subset", .8), ("length_ratio_subset", .9)]
    labels = ["Unadjusted", "Adjusted OLS", "0.7–1.3 length ratio", "0.8–1.2 length ratio", "0.9–1.1 length ratio"]
    colors = ["#659eb7", "#b77956", "#455c76"]
    for ax, task, title in zip(axes.flat, TASKS, TASK_NAMES):
        panel = config(table, task)
        for offset, (step, color) in enumerate(zip(STEPS, colors)):
            for y, (name, lower) in enumerate(selections):
                row = panel.query("milestone == @step and analysis == @name")
                if lower is not None:
                    row = row[row.ratio_min.eq(lower)]
                stat = row.iloc[0]
                ypos = y + (offset - 1) * .22
                if np.isfinite(stat.difference):
                    ax.hlines(ypos, stat.difference_lo, stat.difference_hi, color=color, lw=1.3)
                    ax.plot(stat.difference, ypos, "o", ms=4, color=color)
                else:
                    ax.text(.97 - (2 - offset) * .10, ypos, "NA", transform=ax.get_yaxis_transform(),
                            ha="right", va="center", color=color, fontsize=7)
        ax.axvline(0, color="#777777", lw=.8, ls="--")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - .5, -.5)
        ax.set_title(title, loc="left", weight="bold")
        ax.grid(axis="x", color="#e2e4e7", lw=.7)
    fig.supxlabel("Paired CCR-mean difference (SFT − GRPO)")
    fig.legend(handles=[Patch(color=c, label=f"{s}%") for s, c in zip(STEPS, colors)],
               loc="outside upper center", ncols=3, frameon=False)
    return fig


def plot_all(data, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "axes.axisbelow": True})
    for name, draw in [("Fig1_base_quadrants", base_quadrants), ("Fig2_fixed_group_gains", fixed_gains),
                       ("Fig3_transitions", transitions), ("Fig4_base_q4_trajectories", q4_trajectories),
                       ("Fig5_length_controls", length_controls)]:
        save(draw(data), output, name)
