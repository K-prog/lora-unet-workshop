"""Plots used in the notebooks."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle


def _overlay(image, mask):
    """Paint the mask cyan on top of the photo."""
    img = image.permute(1, 2, 0).cpu().numpy().astype(float)
    m = mask.cpu().numpy().astype(bool)
    img[m] = img[m] * 0.45 + np.array([0, 230, 230]) * 0.55
    return img.astype(np.uint8)


def show_samples(images, masks):
    """8 images with their tooth masks."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 5.6))
    for i, ax in enumerate(axes.flat):
        ax.imshow(_overlay(images[i], masks[i]))
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def show_predictions(images, masks, preds):
    """4 rows: photo | ground truth | each model's prediction. preds: {"name": probabilities}."""
    cols = 2 + len(preds)
    fig, axes = plt.subplots(4, cols, figsize=(3.6 * cols, 10.4))
    for i in range(4):
        panels = [("photo", images[i].permute(1, 2, 0).cpu().numpy()),
                  ("ground truth", _overlay(images[i], masks[i]))]
        panels += [(name, _overlay(images[i], p[i] > 0.5)) for name, p in preds.items()]
        for ax, (title, img) in zip(axes[i], panels):
            ax.imshow(img)
            ax.axis("off")
            if i == 0:
                ax.set_title(title)
    plt.tight_layout()
    plt.show()


def plot_losses(losses):
    """Training loss, smoothed over 25 steps."""
    plt.figure(figsize=(7, 3.5))
    plt.plot(np.convolve(losses, np.ones(25) / 25, mode="valid"))
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.grid(alpha=0.3)
    plt.show()


def plot_scores(scores, ref):
    """Bar chart of IoU: your runs (blue) and our reference runs (grey, hatched)."""
    names = list(scores) + list(ref)
    vals = list(scores.values()) + list(ref.values())
    plt.figure(figsize=(7, 0.45 * len(names) + 1))
    bars = plt.barh(names, vals, color=["tab:blue"] * len(scores) + ["lightgray"] * len(ref))
    for b in bars[len(scores):]:
        b.set_hatch("//")
    for b, v in zip(bars, vals):
        plt.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center")
    plt.xlim(0, 1)
    plt.gca().invert_yaxis()
    plt.title("Tooth IoU on the 165 eval images")
    plt.show()


BLOCKS = [  # name, x, y, channels
    ("inc", 0, 4, 64), ("down1", 1, 3, 128), ("down2", 2, 2, 256), ("down3", 3, 1, 512),
    ("down4", 4, 0, 1024), ("up1", 5, 1, 512), ("up2", 6, 2, 256), ("up3", 7, 3, 128),
    ("up4", 8, 4, 64), ("outc", 9, 4, 2),
]


def draw_unet(model, lora_layers=()):
    """U-shaped diagram of the UNet: channels and weights per block, LoRA blocks in orange."""
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for name, x, y, ch in BLOCKS:
        params = sum(p.numel() for p in model.get_submodule(name).parameters())
        has_lora = any(l.startswith(name + ".") for l in lora_layers)
        ax.add_patch(Rectangle((x - 0.4, y - 0.35), 0.8, 0.7, ec="black",
                               fc="tab:orange" if has_lora else "#dfe6ee"))
        ax.text(x, y + 0.12, name, ha="center", fontsize=11, weight="bold")
        ax.text(x, y + 0.02, f"{ch} ch\n{params:,}", ha="center", va="top", fontsize=8)
    for (_, x0, y0, _), (_, x1, y1, _) in zip(BLOCKS, BLOCKS[1:]):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="->", mutation_scale=12,
                                     shrinkA=22, shrinkB=22))
    for i in range(4):  # skip connections: encoder block -> decoder block at the same height
        _, x0, y0, _ = BLOCKS[i]
        x1 = BLOCKS[8 - i][1]
        ax.add_patch(FancyArrowPatch((x0 + 0.4, y0), (x1 - 0.4, y0), arrowstyle="->",
                                     linestyle="--", color="gray", mutation_scale=10))
    ax.text(4.5, 4.55, "skip connections (copy features across)", ha="center", color="gray")
    ax.text(1.5, -0.4, "ENCODER: what is in the image?", ha="center", color="dimgray")
    ax.text(7.5, -0.4, "DECODER: where exactly is it?", ha="center", color="dimgray")
    ax.set_xlim(-0.6, 9.6)
    ax.set_ylim(-0.7, 4.8)
    ax.axis("off")
    plt.show()


def draw_lora_shapes(out_ch, in_size, rank):
    """W (out x in) next to B (out x rank) and A (rank x in), drawn to scale."""
    s = 4.0 / max(out_ch, in_size)
    w, h = in_size * s, out_ch * s
    r = max(rank * s, 0.03)  # keep rank 1 visible
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.add_patch(Rectangle((0, 0), w, h, fc="#9db4d0", ec="black"))
    ax.text(w / 2, h + 0.12, f"W (frozen)\n{out_ch} x {in_size} = {out_ch * in_size:,}", ha="center")
    ax.text(w + 0.4, h / 2, "+", fontsize=20, va="center", ha="center")
    x0 = w + 0.8
    ax.add_patch(Rectangle((x0, 0), r, h, fc="tab:orange", ec="black"))
    ax.text(x0 + r / 2, h + 0.12, f"B\n{out_ch} x {rank}", ha="center")
    ax.text(x0 + r + 0.15, h / 2, "x", fontsize=16, va="center")
    ax.add_patch(Rectangle((x0 + r + 0.5, h - r), w, r, fc="tab:orange", ec="black"))
    ax.text(x0 + r + 0.5 + w / 2, h + 0.12,
            f"A\n{rank} x {in_size}   ->  B and A together: {rank * (out_ch + in_size):,}", ha="center")
    ax.set_xlim(-0.1, x0 + r + 0.6 + w)
    ax.set_ylim(-0.1, h + 0.7)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.show()


def show_image(path, width=6):
    """Show a PNG/JPG, e.g. a meme."""
    img = plt.imread(path)
    plt.figure(figsize=(width, width * img.shape[0] / img.shape[1]))
    plt.imshow(img)
    plt.axis("off")
    plt.show()
