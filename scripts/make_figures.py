"""Draw results/figures/results.png from results/runs/. Run from the repo root."""

import glob
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import matplotlib.pyplot as plt

from lora_workshop.viz import CARVANA, DUTS, GREY  # importing viz also sets the plot style

runs = {os.path.basename(f)[:-5]: json.load(open(f))["iou"] for f in glob.glob("results/runs/*/*.json")}


def iou(name):  # mean over the seed repeat (name_s1) if there is one
    v = [runs[k] for k in (name, name + "_s1") if k in runs]
    return sum(v) / len(v)


N, R = [25, 50, 100, 200, 500], [1, 2, 4, 8, 16, 32, 64]
panels = [  # solid = LoRA, dashed = all weights trained
    ("More training images", "training images", N, [  # label, color, style, x, run names
        ("DUTS base, LoRA r8", DUTS, "-", N, [f"d_lora_r8_n{n}" for n in N]),
        ("DUTS base, full fine-tune", DUTS, "--", N, [f"d_full_n{n}" for n in N]),
        ("Carvana base, full fine-tune", CARVANA, "--", N, [f"full_n{n}" for n in N]),
        ("from scratch (no base)", GREY, "--", N, [f"scratch_n{n}" for n in N]),
        ("Carvana base, LoRA r8", CARVANA, "-", [50, 200, 500],
         ["lora_r8_lr3e-3_n50", "lora_r8_lr3e-3_n200", "lora_r8_lr3e-3"]),
    ]),
    ("Higher LoRA rank (500 images)", "LoRA rank", R, [
        ("DUTS base", DUTS, "-", R, [f"d_lora_r{r}" for r in (1, 2, 4)] + ["d_lora_r8_n500"]
         + [f"d_lora_r{r}" for r in (16, 32, 64)]),
        ("Carvana base", CARVANA, "-", R, [f"lora_r{r}_lr3e-3_rank" for r in R]),
    ]),
]

fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
for ax, (title, xlabel, ticks, lines) in zip(axes, panels):
    for label, color, style, x, names in lines:
        y = [iou(n) for n in names]
        ax.plot(x, y, style, marker="o", ms=9, mew=2.5, color=color, mfc=color if style == "-" else "white", label=label)
        if len(lines) == 2:  # room to write the first and last value
            for i in (0, -1):
                ax.annotate(f"{y[i]:.3f}", (x[i], y[i]), (18 * (i == 0), -22), textcoords="offset points", ha="center", weight="bold")
    ax.set(xscale="log", xticks=ticks, xticklabels=ticks, xlabel=xlabel, ylabel="tooth IoU")
    ax.set_title(title, loc="left", fontsize=18, pad=12)
    ax.minorticks_off()
    ax.margins(y=0.1)
    ax.legend(frameon=False, fontsize=13, loc="lower right" if len(lines) > 2 else "lower center")
os.makedirs("results/figures", exist_ok=True)
plt.tight_layout(w_pad=3)
plt.savefig("results/figures/results.png", dpi=130)
