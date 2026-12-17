"""Draw results/figures/results.png from results/runs/. Run from the repo root."""

import glob
import json
import os

import matplotlib.pyplot as plt

runs = {os.path.basename(f)[:-5]: json.load(open(f))["iou"] for f in glob.glob("results/runs/*/*.json")}


def iou(name):  # mean over the seed repeat (name_s1) if there is one
    v = [runs[k] for k in (name, name + "_s1") if k in runs]
    return sum(v) / len(v)


BLUE, ORANGE = "#257de0", "#f47230"
N, R = [25, 50, 100, 200, 500], [1, 2, 4, 8, 16, 32, 64]
panels = [
    ("IoU vs training images", "training images", N, [  # label, color, style, x, run names
        ("from scratch", "gray", "-", N, [f"scratch_n{n}" for n in N]),
        ("Carvana base, full fine-tune", ORANGE, "--", N, [f"full_n{n}" for n in N]),
        ("Carvana base, LoRA r8", ORANGE, "-", [50, 200, 500],
         ["lora_r8_lr3e-3_n50", "lora_r8_lr3e-3_n200", "lora_r8_lr3e-3"]),
        ("DUTS base, full fine-tune", BLUE, "--", N, [f"d_full_n{n}" for n in N]),
        ("DUTS base, LoRA r8", BLUE, "-", N, [f"d_lora_r8_n{n}" for n in N]),
    ]),
    ("IoU vs LoRA rank (500 images)", "LoRA rank", R, [
        ("Carvana base (lr 1e-3)", ORANGE, "-", R, [f"lora_r{r}" for r in R]),
        ("DUTS base (lr 3e-3)", BLUE, "-", R[:6], [f"d_lora_r{r}" for r in (1, 2, 4)] + ["d_lora_r8_n500"]
         + [f"d_lora_r{r}" for r in (16, 32)]),
    ]),
]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, (title, xlabel, ticks, lines) in zip(axes, panels):
    for label, color, style, x, names in lines:
        ax.plot(x, [iou(n) for n in names], style, marker="o", color=color, label=label)
    ax.set(xscale="log", xticks=ticks, xticklabels=ticks, xlabel=xlabel, ylabel="tooth IoU", title=title)
    ax.minorticks_off()
    ax.grid(alpha=0.3)
    ax.legend()
os.makedirs("results/figures", exist_ok=True)
plt.tight_layout()
plt.savefig("results/figures/results.png", dpi=120)
