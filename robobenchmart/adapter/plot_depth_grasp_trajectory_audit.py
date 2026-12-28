"""Plot recorded command trajectories from identical simulator starts."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = {"Expert": "#132627", "Original DiT": "#b63748", "Bounded DDIM": "#1669a6",
          "Phase BC": "#ad6721", "Fixed trajectory": "#087e68"}


def plot(data, output):
    fig, axes = plt.subplots(2, len(data), figsize=(5 * len(data), 6.7), squeeze=False)
    fig.suptitle("Grasp and shelf exit: expert vs evaluated commands", x=.065, y=.965,
                 ha="left", fontsize=20, fontweight="bold")
    fig.text(.065, .907, "Identical simulation starts   |   20 Hz   |   command targets, not measured joint positions",
             fontsize=11, color="#4c6161")
    for col, case in enumerate(data):
        expert = np.asarray(case["expert"])
        upper, lower = axes[:, col]
        upper.set_title(f"Level {case['level']}  /  {case['sku']}", loc="left", fontweight="bold")
        valid = [r for r in case["runs"] if len(r["tracked"])]
        original = next(r for r in valid if r["label"] == "Original DiT")
        q = np.asarray(original["tracked"])
        n = min(len(q), len(expert), 60)
        joint = int(np.abs(q[:n, :7] - expert[:n, :7]).mean(0).argmax())
        t = np.arange(len(expert)) / 20.
        lower.plot(t, expert[:, joint], color=COLORS["Expert"], linewidth=2.4, label="Expert")
        for row in valid:
            q = np.asarray(row["tracked"])
            label = row["label"]
            color = COLORS[label]
            n = min(len(q), len(expert))
            e = np.abs(q[:n] - expert[:n, :7]).mean(1)
            upper.plot(t[:min(n, 60)], e[:60], color=color, linewidth=1.7, label=label)
            lower.plot(t[:n], q[:n, joint], color=color, linewidth=1.35)
        upper.set(xlim=(0., 3.), xlabel="First 60 commands  /  seconds", ylabel="7-joint MAE (rad)" if col == 0 else "")
        lower.set(xlim=(0., t[-1]), xlabel="Seconds", ylabel=f"Joint {joint + 1} target (rad)")
        for k, key in enumerate(("close_step", "exit_step")):
            x = (case[key] - 1) / 20.
            lower.axvline(x, color="#8f9d9b", linewidth=.9, linestyle=":")
            lower.text(x - .05 if k == 0 else x + .05, .96 if k == 0 else .87,
                       ("close", "withdraw")[k], transform=lower.get_xaxis_transform(),
                       ha="right" if k == 0 else "left", va="top", fontsize=9, color="#4c6161")
        for ax in (upper, lower):
            ax.grid(alpha=.26, color="#9daeb0")
            ax.spines[["right", "top"]].set_visible(False)
    lines = [plt.Line2D([0], [0], color=color, linewidth=2, label=label)
             for label, color in COLORS.items() if label == "Expert"
             or any(any(run["label"] == label for run in case["runs"]) for case in data)]
    fig.legend(handles=lines, loc="lower center", bbox_to_anchor=(.5, .015), ncol=len(lines), frameon=False)
    fig.subplots_adjust(left=.065, right=.98, bottom=.13, top=.84, wspace=.34, hspace=.48)
    fig.savefig(output, dpi=148, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    plot(json.loads(args.input.read_text(encoding="utf-8")), args.output)
