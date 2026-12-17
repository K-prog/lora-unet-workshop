"""Plots used in the notebooks."""

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
from matplotlib.colors import to_rgb

# one look everywhere: frozen weights = grey-blue, LoRA (trainable) = orange, teeth = cyan
FROZEN, LORA, TEETH, INK, GREY = "#c3cfdd", "#f47230", "#00c8d7", "#1f2933", "#7b8794"
DUTS, CARVANA = "#257de0", "#e24d8b"  # the two base models in charts
plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.labelsize": 14,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": GREY, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e3e8ee", "axes.axisbelow": True, "lines.linewidth": 2.5,
})


def _overlay(image, mask):
    """Paint the mask cyan on top of the photo."""
    img = image.permute(1, 2, 0).cpu().numpy().astype(float)
    m = mask.cpu().numpy().astype(bool)
    img[m] = img[m] * 0.45 + np.array(to_rgb(TEETH)) * 255 * 0.55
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
                ax.set_title(title, fontsize=17)
    plt.tight_layout()
    plt.show()


def plot_losses(losses):
    """Training loss, smoothed over 25 steps."""
    plt.figure(figsize=(8, 3.6))
    plt.plot(np.convolve(losses, np.ones(25) / 25, mode="valid"), color=LORA)
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.show()


def plot_scores(scores, ref):
    """Bar chart of IoU: your runs (orange) and our reference runs (grey, hatched)."""
    names = list(scores) + list(ref)
    vals = list(scores.values()) + list(ref.values())
    plt.figure(figsize=(9, 0.55 * len(names) + 1.2))
    bars = plt.barh(names, vals, color=[LORA] * len(scores) + [FROZEN] * len(ref))
    for b in bars[len(scores):]:
        b.set(hatch="//", edgecolor="white")
    for b, v in zip(bars, vals):
        plt.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", weight="bold")
    plt.xlim(0, 1.08)
    plt.gca().invert_yaxis()
    plt.grid(False)
    plt.title("Tooth IoU on the 165 eval images")
    plt.show()


def show_image(path, width=6):
    """Show a PNG/JPG, e.g. a meme."""
    img = plt.imread(path)
    plt.figure(figsize=(width, width * img.shape[0] / img.shape[1]))
    plt.imshow(img)
    plt.axis("off")
    plt.show()


def show_gif(path, width=900):
    """Play an animation from assets/visuals/."""
    display(Image(filename=path, width=width))
