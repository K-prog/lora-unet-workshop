"""Render the workshop animations into assets/visuals/. Run from the repo root:

    python scripts/make_visuals.py              # all of them
    python scripts/make_visuals.py lora_idea    # only one

training_progress needs a GPU the first time: it trains LoRA and records the predictions.
"""

import glob
import importlib
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

from lora_workshop.data import CACHE
from lora_workshop.viz import CARVANA, DUTS, FROZEN, GREY, INK, LORA, TEETH

OUT = "assets/visuals"
FPS = 12
SNAP_STEPS = [*range(0, 50, 5), *range(50, 100, 10), *range(100, 501, 25)]  # when to look at the model


# ---------------------------------------------------------------- drawing kit

def ease(t, a=0.0, b=1.0):
    """0 before time a, 1 after time b, smooth in between."""
    t = np.clip((t - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def box(ax, x, y, w, h, color, alpha=1.0, r=0.08, **kw):
    """Rounded rectangle."""
    if alpha > 0.01 and w > 0 and h > 0:
        style = f"round,pad=0,rounding_size={min(r, w / 2, h / 2)}"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=color, ec="none", alpha=alpha, **kw))


def matrix(ax, x, y, w, h, color, alpha=1.0, cell=0.3):
    """A box with faint cell lines, so it reads as a table of numbers."""
    box(ax, x, y, w, h, color, alpha, r=0.05)
    for gx in np.arange(x + cell, x + w - 0.01, cell):
        ax.plot([gx, gx], [y, y + h], color="white", lw=1, alpha=0.55 * alpha)
    for gy in np.arange(y + cell, y + h - 0.01, cell):
        ax.plot([x, x + w], [gy, gy], color="white", lw=1, alpha=0.55 * alpha)


def arrow(ax, a, b, color=GREY, alpha=1.0, **kw):
    if alpha > 0.01:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.8,
                                     shrinkA=0, shrinkB=0, alpha=alpha, **kw))


def text(ax, x, y, s, size=16, color=INK, alpha=1.0, weight="normal", ha="center", va="center", **kw):
    if alpha > 0.01:
        ax.text(x, y, s, fontsize=size, color=color, alpha=alpha, weight=weight, ha=ha, va=va, **kw)


def animate(name, draw, seconds, **gif):
    """Call draw(ax, t) for every frame on a 16 x 9 canvas (1200 x 675 px) and save the GIF."""
    fig = plt.figure(figsize=(12, 6.75), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    frames = []
    for t in np.arange(0, seconds + 1e-6, 1 / FPS):
        ax.clear()
        ax.axis("off")
        draw(ax, t)
        ax.set(xlim=(0, 16), ylim=(0, 9))
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    save_gif(name, frames, **gif)


def save_gif(name, frames, hold=1.5, tol=0):
    """One shared palette; pixels that did not change are stored as transparent (small file).

    tol > 0 also skips pixels that changed by less than tol (for photos), except in the last frame.
    """
    sample = Image.fromarray(np.concatenate(frames[::max(1, len(frames) // 8)], 1))
    palette = sample.quantize(255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    colors = np.resize(palette.getpalette(), (256, 3))  # newer Pillow returns fewer than 256 colours
    colors[colors.min(1) > 246] = 255  # keep white clean
    colors[255] = (255, 0, 255)        # index 255 will mean "transparent": no pixel may use it
    spare = np.abs(colors[:255] - colors[255]).sum(1).argmin()
    palette.putpalette(colors.flatten().tolist())
    idx = [np.asarray(Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE)) for f in frames]
    idx = [np.where(i == 255, spare, i).astype(np.uint8) for i in idx]
    shown, out = colors[idx[0]], [idx[0]]
    for n, i in enumerate(idx[1:], 2):
        changed = np.abs(colors[i] - shown).sum(-1) > (tol if n < len(idx) else 0)
        shown = np.where(changed[..., None], colors[i], shown)
        out.append(np.where(changed, i, 255).astype(np.uint8))
    out = [Image.fromarray(o, "P") for o in out]
    for o in out:
        o.putpalette(palette.getpalette())
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/{name}.gif"
    out[0].save(path, save_all=True, append_images=out[1:], loop=0, disposal=1, transparency=255,
                optimize=False, duration=[1000 // FPS] * (len(out) - 1) + [int(hold * 1000)])
    print(f"{path}: {len(out)} frames, {os.path.getsize(path) / 2**20:.2f} MB")


# ---------------------------------------------------------------- 1. the LoRA idea

def lora_idea():
    from matplotlib.colors import to_rgb

    out_ch, in_ch, k, rank = 1024, 1024, 3, 8  # down4.maxpool_conv.1.double_conv.3: the 2nd conv of block down4
    in_size = in_ch * k * k                    # one filter laid out flat = one row of W
    n_w, n_ba = out_ch * in_size, rank * (out_ch + in_size)
    Co, Ci, K1, K2 = (rf"$\mathregular{{{s}}}$" for s in ("C_{out}", "C_{in}", "k_1", "k_2"))
    dims = [(Co, f"{out_ch:,}"), (Ci, f"{in_ch:,}"), (K1, str(k)), (K2, str(k))]
    x0, y0, w, h = 0.8, 2.9, 5.9, 3.0   # W
    x1 = 9.3                            # where B @ A appears
    # the kernel: per filter a stack of 3 x 3 grids. They sit on whole pixels (1 px = 1/75): see grid()
    stacks = [(1.28, "filter 1"), (3.04, "filter 2"), (5.08, f"filter {out_ch:,}")]
    sy, c0, shift = 3.92, 0.36, 0.2     # a stack: bottom, cell size, shift from one grid to the next
    tints = [FROZEN, "#abbacc", "#93a3b8"]        # the grids drawn per filter: input channel 1, 2 and the last
    lane, ly, c1 = [7.2, 9.7, 12.8], 4.48, 20 / 75   # where filter 1 is laid out: x of each grid, y, cell size
    levels = [0, 1, 2, 3, 4, 3, 2, 1, 0]          # the 9 UNet blocks, as in unet.gif; down4 is the lowest
    chain = [("max-pool", 1.25), ("conv 3 × 3", 1.41), ("BN", 0.53), ("ReLU", 0.75)]  # name, width when drawn
    chain += chain[1:]                            # block down4 = max-pool, then DoubleConv
    at = {"layer": 0.0, "kernel": 2.0, "cin": 3.7, "k": 5.3, "flat": 7.1, "w": 9.9, "ba": 12.2, "mul": 13.9,
          "add": 15.7, "back": 17.7}              # when each step starts
    captions = {"layer": "A real layer of our UNet: the 2nd conv 3 × 3 in encoder block down4",
                "kernel": f"Its kernel: {Co} = {out_ch:,} filters, one per output channel",
                "cin": f"Each filter: {Ci} = {in_ch:,} grids, one per input channel",
                "k": f"Each grid: {K1} × {K2} = {k} × {k} numbers (height × width)",
                "flat": "Flatten: lay the numbers of one filter out in a row",
                "w": f"One row per filter: the kernel is now a matrix W, {out_ch:,} × {in_size:,}",
                "ba": f"Add two thin matrices next to it: B and A, rank r = {rank}",
                "mul": "Multiply them: B · A is as big as W",
                "add": "Add it on top of W. Only B and A were trained",
                "back": f"Reshape back to {Co} × {Ci} × {K1} × {K2}: a normal conv kernel again"}

    def label(ax, x, y, s, *args, **kw):
        """text() placed by its baseline: subscripts would shift a centred text."""
        text(ax, x, y, s, *args, va="baseline", **kw)

    def mix(color, a):
        """color faded towards white. Used instead of alpha, so a faded grid still hides what is behind it."""
        return tuple(1 - (1 - np.array(to_rgb(color))) * a)

    def grid(ax, x, y, color, edge, fade, z):
        """One 3 x 3 grid with its edge. Fill and lines share the zorder z, so a grid drawn later covers all of it."""
        if fade > 0.01:
            line = dict(color="white", lw=1, zorder=z, solid_capstyle="butt")
            box(ax, x - 0.04, y - 0.04, 3 * c0 + 0.08, 3 * c0 + 0.08, mix(edge, fade), r=0.06, zorder=z)
            ax.add_patch(Rectangle((x, y), 3 * c0, 3 * c0, fc=mix(color, fade), ec="none", zorder=z))
            for d in (26.25 / 75, 54.25 / 75):  # pixels 26 and 54 of the grid's 81, from the left and from the top:
                ax.plot([x + d] * 2, [y, y + 3 * c0], **line)             # 3 cells of 25 px between 3 px of line
                ax.plot([x, x + 3 * c0], [y + 3 * c0 - d] * 2, **line)

    def span(ax, a, b, alpha):
        """A measuring line from a to b."""
        if alpha > 0.01:
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle="|-|", mutation_scale=3.5, color=GREY, lw=1.3,
                                         shrinkA=0, shrinkB=0, alpha=alpha))

    def shape(ax, name, x, alpha):
        """The kernel's shape: the symbols, and their numbers below. x: centre of the first column."""
        label(ax, x0, 6.62, name, 20, INK, alpha, "bold", ha="left")
        for n, (sym, num) in enumerate(dims):
            cx = x + [0, 1.44, 2.58, 3.38][n]
            label(ax, cx, 6.62, sym, 16, INK, alpha)
            label(ax, cx, 6.2, num, 16, GREY, alpha)
            if n:
                for y in (6.62, 6.2):
                    label(ax, x + [0.72, 2.16, 2.98][n - 1], y, "×", 16, GREY, alpha)

    def where(ax, alpha):
        """The UNet with this layer marked, and what is inside its block."""
        blocks, x = [], 8.4
        for lv in levels:  # a block = its 2 conv layers, drawn as slabs: more channels = wider
            sw, sh, y = 0.008 * (64 * 2 ** lv) ** 0.5, 0.75 * 0.8 ** lv, 6.55 - [0, 0.55, 1.02, 1.42, 1.78][lv]
            blocks.append((x + sw + 0.015, y, sh, 2 * sw + 0.03))
            for n in (0, 1):
                box(ax, x + n * (sw + 0.03), y - sh / 2, sw, sh, INK if lv == 4 and n else FROZEN, alpha, r=0.03)
            x += 2 * sw + 0.03 + 0.35
        for i in range(4):  # skip connections
            (xa, y, sh, wa), (xb, _, _, wb) = blocks[i], blocks[8 - i]
            ax.plot([xa + wa / 2 + 0.06, xb - wb / 2 - 0.06], [y + 0.3 * sh] * 2, color=GREY, lw=1,
                    ls=(0, (4, 3)), alpha=alpha)
        for (xa, ya, ha_, wa), (xb, yb, hb, wb) in zip(blocks, blocks[1:]):
            s = 1 if yb > ya else -1
            ax.plot([xa + wa / 2 + 0.05, xb - wb / 2 - 0.05], [ya + s * 0.2 * ha_, yb - s * 0.2 * hb], color=GREY,
                    lw=1.2, alpha=alpha)
        text(ax, blocks[1][0], 4.82, "encoder", 13, GREY, alpha)
        text(ax, blocks[7][0], 4.82, "decoder", 13, GREY, alpha)
        text(ax, blocks[4][0], 4.42, "down4", 13.5, INK, alpha, "bold")
        arrow(ax, (blocks[4][0], 4.24), (blocks[4][0], 3.93), alpha=alpha)

        # inside block down4
        box(ax, 7.04, 2.35, 8.16, 1.55, "#eef1f5", alpha, r=0.12)
        box(ax, 8.57, 2.47, 6.53, 1.1, "white", alpha, r=0.1)
        text(ax, 7.19, 3.65, "down4", 13.5, INK, alpha, "bold", ha="left")
        text(ax, 8.72, 3.33, "DoubleConv", 13, INK, alpha, "bold", ha="left")
        x = 7.14
        for n, (name, pw) in enumerate(chain):
            this = n == 4  # the 2nd conv
            pw += 0.14 * this
            if n:
                arrow(ax, (x - (0.24 if n == 1 else 0.15), 2.85), (x - 0.02, 2.85), alpha=alpha)
            box(ax, x, 2.62, pw, 0.46, INK if this else FROZEN, alpha, r=0.1)
            text(ax, x + pw / 2, 2.84, name, 12.5, "white" if this else INK, alpha, "bold" if this else "normal")
            if this:
                text(ax, x + pw / 2, 2.02, f"{in_ch:,} channels in → {out_ch:,} channels out", 13.5, INK, alpha)
            x += pw + (0.26 if n == 0 else 0.17)

    def draw(ax, t):
        def on(step, a=0.0, b=0.5):
            """0 before the step, rising to 1 between a and b seconds into it."""
            return ease(t, at[step] + a, at[step] + b)

        text(ax, 0.8, 8.35, "LoRA: freeze W, train two thin matrices", 27, weight="bold", ha="left")
        label(ax, 0.8, 7.54, [captions[s] for s in at if t >= at[s]][-1], 16.5, GREY, ha="left")
        where(ax, on("layer", 0, 0.6) * (1 - on("flat", 0, 0.4)))
        tag = on("flat", 0.2, 0.6)  # a reminder of where we are, once the picture is gone
        text(ax, 15.2, 7.99, "encoder block down4", 13.5, INK, tag, "bold", ha="right")
        text(ax, 15.2, 7.63, "DoubleConv → 2nd conv 3 × 3", 12.5, GREY, tag, ha="right")

        # the kernel: per filter a stack of 3 x 3 grids. Shown at the start, and again at the end
        back, w_gone = on("back", 0.3, 0.8), 1 - on("back", 0, 0.45)  # W fades out, then the kernel fades in
        start = on("kernel", 0, 0.6) * (1 - on("w", 0, 0.4))
        fly, land = on("flat", 0.3, 1.1), on("w", 0, 0.8)  # what filter 1 does, see below
        seen = 1 - on("flat", 0, 0.3)                      # the symbols are explained until then
        room = on("k", 0, 0.3) * (1 - on("flat", 0.3, 0.6))  # the filter names step down to make room for k2
        for n, (sx, name) in enumerate(stacks):
            fade = start * (1 - 0.6 * fly * (n == 0)) + back  # filter 1 goes pale while its numbers are away
            for i in (2, 1, 0):  # back to front
                grid(ax, sx + i * shift, sy + i * shift, tints[i], LORA if back else "white", fade, 1.2 if n else 1)
            text(ax, sx + 1.5 * c0, sy - 0.36 - 0.44 * room, name, 14, GREY, start + back)
        text(ax, (stacks[1][0] + stacks[2][0] + 3 * c0 + 2 * shift) / 2, sy + 0.7, "…", 24, GREY, start + back)
        shape(ax, "kernel", 2.8, start)
        shape(ax, "W′", 1.98, back)

        # what the symbols mean, one at a time
        sx, right = stacks[0][0], stacks[2][0] + 3 * c0 + 2 * shift
        top, mark = sy + 3 * c0 + 2 * shift, on("kernel", 0.6, 1.0) * seen
        span(ax, (sx, sy - 1.12), (right, sy - 1.12), mark)  # across all filters
        label(ax, (sx + right) / 2, sy - 1.48, f"{Co} = {out_ch:,} filters", 13.5, INK, mark)
        mark = on("cin", 0, 0.4) * seen
        span(ax, (sx - 0.1, top - 2 * shift + 0.1), (sx + 2 * shift - 0.1, top + 0.1), mark)  # into filter 1
        label(ax, sx + 1.5 * c0 + shift, top + 0.3, f"{Ci} = {in_ch:,} grids", 13.5, INK, mark)
        mark = on("k", 0.2, 0.5) * seen
        span(ax, (sx - 0.14, sy), (sx - 0.14, sy + 3 * c0), mark)  # up and along its front grid
        text(ax, sx - 0.38, sy + 1.5 * c0, f"{K1} = {k}", 13.5, INK, mark, rotation=90)
        span(ax, (sx, sy - 0.14), (sx + 3 * c0, sy - 0.14), mark)
        label(ax, sx + 1.5 * c0, sy - 0.46, f"{K2} = {k}", 13.5, INK, mark)

        # filter 1: its grids fly out (passing behind the other filters), unroll into one row, and land as the
        # first row of W
        ux, uy = on("flat", 1.4, 1.9), on("flat", 1.9, 2.3)  # rows slide apart, then line up
        cw, ch = c0 + (c1 - c0) * fly + (w / 27 - c1) * land, c0 + (c1 - c0) * fly + (0.3 - c1) * land
        for i in (2, 1, 0) if 0 < fly and t < at["w"] + 0.9 else ():
            for r in range(3):  # the 3 rows of the grid, top one first
                p0 = np.array([stacks[0][0] + i * shift, sy + i * shift + (2 - r) * c0])  # in the stack
                p1 = np.array([lane[i] + 3 * c1, ly + (1 - r) * c1])        # as a grid, out on the right
                p2 = np.array([lane[i] + 3 * r * c1, ly])                   # unrolled
                p3 = np.array([x0 + (3 * i + r) * w / 9, y0 + h - 0.3])     # top row of W
                x, y = p0 + (p1 - p0) * fly + (p2 - p1) * (ux, uy) + (p3 - p2) * land
                for j in range(3):
                    ax.add_patch(Rectangle((x + j * cw, y), cw, ch, fc=tints[i], ec="white", lw=1,
                                           alpha=1 - on("w", 0.7, 0.9), zorder=1.1 if t < at["w"] else 1.3))
        out = on("flat", 0.9, 1.3) * (1 - on("w", 0, 0.3))
        for x, name in zip(lane, ["1", "2", f"{in_ch:,}"]):
            text(ax, x + 4.5 * c1, ly + 2 * c1 + 0.32, f"input channel {name}", 13.5, GREY, out)
        text(ax, (lane[1] + 9 * c1 + lane[2]) / 2, ly + c1 / 2, "…", 24, GREY, out)
        label(ax, (lane[0] + lane[2] + 9 * c1) / 2, ly - 0.58,
              f"filter 1 as one row: {Ci} × {K1} × {K2} = {in_size:,} numbers",
              15, INK, on("flat", 2.2, 2.6) * (1 - on("w", 0, 0.3)), "bold")

        # W, frozen: the other filters fill in the rows below
        rows = 1 + int(9 * on("w", 0.9, 1.6))
        matrix(ax, x0, y0 + h - 0.3 * rows, w, 0.3 * rows, FROZEN, on("w", 0.7, 0.9) * w_gone)
        a = on("w", 1.4, 1.9)
        text(ax, x0, y0 + h + 0.32, "W", 20, alpha=a * w_gone, weight="bold", ha="left")
        text(ax, x0 + 0.55, y0 + h + 0.3, "frozen", 16, GREY, a * w_gone, ha="left")
        label(ax, x0 + w / 2, y0 - 0.4, f"{Ci} · {K1} · {K2} = {in_size:,} columns", 15, GREY, a * w_gone)
        text(ax, x0 - 0.3, y0 + h / 2, f"{Co} = {out_ch:,} rows", 15, GREY, a * w_gone, rotation=90)

        # B and A slide in
        b = on("ba", 0, 0.9)
        matrix(ax, x1 - 0.55 - (1 - b), y0, 0.3, h, LORA, b)
        matrix(ax, x1, y0 + h + 0.25 + (1 - b), w, 0.3, LORA, b)
        named = on("ba", 0.8, 1.1)  # once they are in place
        label(ax, x1 - 0.4, y0 - 0.43, "B", 20, LORA, named, "bold")
        label(ax, x1 - 0.1, y0 - 0.43, f"{Co} × r = {out_ch:,} × {rank}", 15, GREY, named, ha="left")
        label(ax, x1, y0 + h + 0.77, "A", 20, LORA, named, "bold", ha="left")
        label(ax, x1 + 0.45, y0 + h + 0.77, f"r × ({Ci}·{K1}·{K2}) = {rank} × {in_size:,}", 15, GREY, named,
              ha="left")

        # B @ A grows out of the corner, then moves onto W
        g, m = on("mul", 0, 1.3), on("add", 0, 1.2)
        if g > 0:
            ax.add_patch(Rectangle((x1, y0), w, h, fc="none", ec=LORA, lw=1.5, ls=(0, (4, 4)), alpha=0.6 * g))
            xd = x1 + (x0 - x1) * m
            matrix(ax, xd, y0 + h * (1 - g), w * g, h * g, LORA, 0.85 * (1 - on("add", 1.0, 1.5)))
            ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec=LORA, lw=4, alpha=on("add", 1.0, 1.5) * w_gone))
            text(ax, xd + w / 2, y0 + h / 2, "B · A", 30, "white", on("mul", 1.0, 1.4) * (1 - on("add", 0.8, 1.2)), "bold")
        text(ax, x0 + w / 2, y0 + h / 2, "W", 44, "white", a * (1 - on("add", 0, 0.6)), "bold")
        text(ax, x0 + w / 2, y0 + h / 2, "W + B · A", 30, INK, on("add", 1.1, 1.5) * w_gone, "bold")
        text(ax, (x0 + w + x1 - 0.55) / 2, y0 + h / 2, "+", 40, GREY, named * (1 - on("add", 0, 0.3)))

        # the formula, where B @ A used to be
        f = on("add", 1.5, 2.0)
        text(ax, x1 + w / 2, y0 + h / 2 + 0.45, "W′ = W + B · A", 30, alpha=f, weight="bold")
        text(ax, x1 + w / 2, y0 + h / 2 - 0.5, f"train {n_ba / n_w:.1%} of the numbers", 20, LORA, f, "bold")

        # counters
        bx, bw = 6.9, 8.3
        text(ax, 0.8, 1.45, "W", 18, alpha=a, weight="bold", ha="left")
        text(ax, 2.0, 1.45, f"{n_w:,} numbers", 17, alpha=a, ha="left")
        box(ax, bx, 1.25, bw * a, 0.4, FROZEN, a)
        text(ax, 0.8, 0.65, "B + A", 18, LORA, b, "bold", ha="left")
        text(ax, 2.0, 0.65, f"{n_ba:,} numbers", 17, alpha=b, ha="left")
        box(ax, bx, 0.45, bw * n_ba / n_w * b, 0.4, LORA, b, r=0.02)
        text(ax, bx + 0.25, 0.65, f"{n_ba / n_w:.1%} of W", 16, GREY, on("ba", 1.0, 1.4), ha="left")

    animate("lora_idea", draw, at["back"] + 0.9)


# ---------------------------------------------------------------- 2. the rank dial

def rank_dial():
    run = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob("results/runs/*/*.json")}
    ranks = [1, 2, 4, 8, 16, 32, 64]
    duts = [run[n]["iou"] for n in ("d_lora_r1", "d_lora_r2", "d_lora_r4", "d_lora_r8_n500", "d_lora_r16",
                                    "d_lora_r32", "d_lora_r64")]
    carvana = [run[f"lora_r{r}_lr3e-3_rank"]["iou"] for r in ranks]
    per_rank, total = run["lora_r1"]["trainable"], run["lora_r1"]["total"]
    gx, gy, gw, gh = 3.9, 3.0, 3.2, 2.2    # the B @ A outline
    cx, cy, cw, ch = 9.1, 1.5, 5.7, 4.9    # the chart
    lo, hi = 0.838, 0.925

    def px(i):
        return cx + 0.35 + i * (cw - 0.7) / 6

    def py(v):
        return cy + (v - lo) / (hi - lo) * ch

    def curve(ax, vals, pos, color, dy, dx=0.0, ha="center"):
        """The line up to rank number pos (a float), with the first and the newest value written out."""
        pos = min(pos, len(vals) - 1)
        n = int(pos)
        xs, ys = [px(i) for i in range(n + 1)], [py(v) for v in vals[:n + 1]]
        if pos > n:
            xs.append(px(pos))
            ys.append(py(vals[n]) + (pos - n) * (py(vals[n + 1]) - py(vals[n])))
        ax.plot(xs, ys, color=color, lw=3.5, solid_capstyle="round")
        ax.scatter(xs[:n + 1], ys[:n + 1], s=110, color=color, edgecolor="white", linewidth=2, zorder=3)
        for i in {0, n}:
            text(ax, px(i) + dx, py(vals[i]) + dy, f"{vals[i]:.3f}", 15, weight="bold", ha=ha)

    def draw(ax, t):
        pos = sum(ease(t, 1.2 * i, 1.2 * i + 0.6) for i in range(1, 7))  # which rank we are at, 0..6
        end = ease(t, 8.0, 8.5)
        text(ax, 0.8, 8.35, "Rank: how thick are B and A?", 27, weight="bold", ha="left")
        text(ax, 0.8, 7.62, "More rank = more numbers to train. Does the score follow?", 16.5, GREY, 1 - end, ha="left")
        text(ax, 0.8, 7.62, "Good base: rank barely matters. Car base: best at rank 4-8, worse above", 16.5, LORA, end, "bold", "left")

        # left: B and A get thicker
        th = max(0.022 * 2 ** pos, 0.045)
        text(ax, 0.8, 6.9, "rank", 16, GREY, ha="left")
        text(ax, 0.8, 6.25, f"r = {ranks[round(pos)]}", 42, LORA, weight="bold", ha="left")
        ax.add_patch(Rectangle((gx, gy), gw, gh, fc="#fef1ea", ec=LORA, lw=1.5, ls=(0, (4, 4))))
        text(ax, gx + gw / 2, gy + gh / 2 + 0.2, "B · A", 24, LORA, weight="bold")
        text(ax, gx + gw / 2, gy + gh / 2 - 0.4, "same size as W", 14, GREY)
        box(ax, gx - 0.1 - th, gy, th, gh, LORA, r=0.04)
        box(ax, gx, gy + gh + 0.1, gw, th, LORA, r=0.04)
        text(ax, gx - 0.1 - th / 2, gy - 0.32, "B", 18, LORA, weight="bold")
        text(ax, gx + gw + 0.28, gy + gh + 0.1 + th / 2, "A", 18, LORA, weight="bold")

        # left: how many numbers that is
        n = round(per_rank * 2 ** pos)
        text(ax, 0.8, 2.0, f"{n:,}", 24, weight="bold", ha="left")
        text(ax, 3.55, 1.97, "numbers to train", 16, GREY, ha="left")
        box(ax, 0.8, 1.15, 5.8, 0.36, FROZEN)
        box(ax, 0.8, 1.15, max(5.8 * n / total, 0.05), 0.36, LORA, r=0.03)
        text(ax, 0.8, 0.7, f"{n / total:.1%} of the UNet's {total / 1e6:.1f} M weights", 15, GREY, ha="left")

        # right: the IoU we measured at each rank
        text(ax, cx - 0.65, cy + ch + 0.42, "tooth IoU (500 images, 2000 steps, lr 3e-3)", 14, GREY, ha="left")
        for v in (0.84, 0.86, 0.88, 0.90, 0.92):
            ax.plot([cx, cx + cw], [py(v), py(v)], color="#e3e8ee", lw=1.2, zorder=0)
            text(ax, cx - 0.15, py(v), f"{v:.2f}", 14, GREY, ha="right")
        for i, r in enumerate(ranks):
            now = i == round(pos)
            text(ax, px(i), cy - 0.3, str(r), 15, INK if now else GREY, weight="bold" if now else "normal")
        text(ax, cx + cw / 2, cy - 0.8, "rank r", 14, GREY)
        ax.plot([px(pos)] * 2, [cy, cy + ch], color=LORA, lw=1.5, alpha=0.5 * (1 - end), zorder=1)
        curve(ax, duts, pos, DUTS, dy=-0.36)
        curve(ax, carvana, pos, CARVANA, dy=-0.36, dx=0.12, ha="left")
        ax.scatter([px(0) + 0.1], [py(duts[0]) + 0.75], s=90, color=DUTS)
        text(ax, px(0) + 0.3, py(duts[0]) + 0.75, "DUTS base (similar task)", 15, weight="bold", ha="left")
        ax.scatter([px(1) + 0.25], [py(0.858)], s=90, color=CARVANA)
        text(ax, px(1) + 0.45, py(0.858), "Carvana base (cars)", 15, weight="bold", ha="left")

    animate("rank_dial", draw, 8.6)


# ---------------------------------------------------------------- 3. the UNet, and where LoRA goes

def unet(lora=False):
    import torch.nn as nn
    from lora_workshop import add_lora, count_params, load_teeth
    from lora_workshop.unet import UNet
    from lora_workshop.viz import _overlay

    net = UNet()
    total = count_params(net)[1]
    images, masks = load_teeth("eval", n=1)
    photo, answer = images[0].permute(1, 2, 0).cpu().numpy() / 255, _overlay(images[0], masks[0]) / 255
    yc, hs = [6.4, 5.3, 4.35, 3.55, 2.85], [1.5, 1.2, 0.95, 0.75, 0.6]  # centre and height of each level

    # lay the 9 blocks out as a U: each one is its 2 conv layers drawn as slabs
    blocks, slabs, x = [], [], 2.2
    for (name, m), lv in zip(net.named_children(), [0, 1, 2, 3, 4, 3, 2, 1, 0]):
        ch = [c for c in m.modules() if isinstance(c, nn.Conv2d)][-1].out_channels
        sw = 0.016 * ch ** 0.5  # more channels = wider slab
        blocks.append((name, x + sw + 0.03, yc[lv], hs[lv], 2 * sw + 0.06, ch, sum(p.numel() for p in m.parameters())))
        slabs += [(x, yc[lv], sw, hs[lv]), (x + sw + 0.06, yc[lv], sw, hs[lv])]
        x += 2 * sw + 0.06 + 0.7
    xo = x - 0.2  # the last 1 x 1 conv
    slabs.append((xo, yc[0], 0.12, hs[0]))
    if lora:
        add_lora(net, rank=8)
    n_lora = count_params(net)[0]
    tile = [(1.0, yc[0], 1.0)] + [(b[1], b[2], 0.72 * b[3] / 1.5 + 0.1) for b in blocks] \
        + [(xo + 0.06, yc[0], 0.7), (xo + 1.3, yc[0], 1.0)]  # where the travelling picture stops: x, y, size

    def weights(n):
        return f"{n / 1e6:.1f} M" if n >= 1e6 else f"{n / 1e3:.0f} k" if n >= 1e3 else str(n)

    def picture(ax, img, x, y, size, alpha=1.0):
        ax.imshow(img, extent=(x - 0.7 * size, x + 0.7 * size, y - 0.467 * size, y + 0.467 * size),
                  aspect="auto", zorder=5, alpha=alpha)

    def draw(ax, t):
        u = 11 * np.clip((t - 0.5) / 3.8, 0, 1)   # how far the picture has travelled (stop number)
        lit = int(np.clip((t - 4.9) / 0.17 + 1, 0, len(slabs))) if lora else 0  # conv layers with LoRA so far
        done = ease(t, 8.2, 8.6)
        if lora:
            text(ax, 0.8, 8.35, "Where LoRA goes in the UNet", 27, weight="bold", ha="left")
            cap = ("The pretrained UNet: every weight is frozen" if t < 4.9 else
                   "Each conv layer gets its own B and A")
        else:
            text(ax, 0.8, 8.35, "The UNet: photo in, tooth mask out", 27, weight="bold", ha="left")
            cap = "Down: smaller picture, more channels. Up: back to full size"
        text(ax, 0.8, 7.62, cap, 16.5, GREY, ha="left")

        # skip connections and arrows
        for i in range(4):
            (_, xa, y, h, wa, *_), (_, xb, _, _, wb, *_) = blocks[i], blocks[8 - i]
            ax.plot([xa + wa / 2 + 0.08, xb - wb / 2 - 0.1], [y + 0.3 * h] * 2, color=GREY, lw=1.5, ls=(0, (5, 4)))
            arrow(ax, (xb - wb / 2 - 0.12, y + 0.3 * h), (xb - wb / 2 - 0.04, y + 0.3 * h))
        text(ax, (blocks[0][1] + blocks[8][1]) / 2, yc[0] + 0.3 * hs[0] + 0.25,
             "skip connections: copy the sharp details across", 13.5, GREY)
        for (_, xa, ya, ha_, wa, *_), (_, xb, yb, hb, wb, *_) in zip(blocks, blocks[1:]):
            s = 1 if yb > ya else -1  # going up or down
            a, b = (xa + wa / 2 + 0.07, ya + s * 0.2 * ha_), (xb - wb / 2 - 0.07, yb - s * 0.2 * hb)
            arrow(ax, a, b)
            if s > 0:  # the up-sampling layer sits on the way up
                box(ax, (a[0] + b[0]) / 2 - 0.19, (a[1] + b[1]) / 2 - 0.19, 0.38, 0.38, "#93a3b8", r=0.1, zorder=3)
                text(ax, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, "↑", 13, "white", weight="bold", zorder=4)
        arrow(ax, (1.78, yc[0]), (blocks[0][1] - blocks[0][4] / 2 - 0.07, yc[0]))
        arrow(ax, (blocks[8][1] + blocks[8][4] / 2 + 0.07, yc[0]), (xo - 0.07, yc[0]))
        arrow(ax, (xo + 0.19, yc[0]), (xo + 0.52, yc[0]))

        # conv layers: frozen, or lit up once LoRA is attached
        for k, (sx, sy, sw, sh) in enumerate(slabs):
            pop = 0.12 * (1 - ease(t, 4.9 + 0.17 * k, 5.3 + 0.17 * k)) if k < lit else 0
            box(ax, sx - pop / 2, sy - sh / 2 - pop / 2, sw + pop, sh + pop, LORA if k < lit else FROZEN, r=0.05)
        for name, bx, by, bh, _, ch, n in blocks:
            text(ax, bx, by - bh / 2 - 0.27, name, 13.5, weight="bold")
            text(ax, bx, by - bh / 2 - 0.58, f"{ch} ch", 12.5, GREY)
            text(ax, bx, by - bh / 2 - 0.87, weights(n), 12.5, GREY)
        text(ax, xo + 0.06, yc[0] - hs[0] / 2 - 0.27, "outc", 13.5, weight="bold")

        # the photo travels through and comes out as a mask
        picture(ax, photo, 1.0, yc[0], 1.0)
        text(ax, 1.0, yc[0] - 0.75, "photo", 13.5, weight="bold")
        box(ax, xo + 0.6, yc[0] - 0.467, 1.4, 0.934, "#eef1f5", r=0.03)
        picture(ax, answer, xo + 1.3, yc[0], 1.0, ease(u, 10.6, 11))
        text(ax, xo + 1.3, yc[0] - 0.75, "tooth mask", 13.5, weight="bold")
        if 0 < u < 11:
            i = int(u)
            k = ease(u - i, 0.15, 0.85)
            x, y, size = (np.array(tile[i]) * (1 - k) + np.array(tile[i + 1]) * k)
            mixed = photo + (answer - photo) * np.clip((u - 5) / 5, 0, 1)
            box(ax, x - 0.7 * size - 0.05, y - 0.467 * size - 0.05, 1.4 * size + 0.1, 0.934 * size + 0.1, TEETH,
                r=0.04, zorder=4)
            picture(ax, mixed, x, y, size)

        # what the two halves do
        text(ax, 3.1, 2.15, "encoder", 17, weight="bold")
        text(ax, 3.1, 1.72, "what is in the picture?", 14, GREY)
        text(ax, 12.6, 2.15, "decoder", 17, weight="bold")
        text(ax, 12.6, 1.72, "where exactly is it?", 14, GREY)

        # legend and counter
        lx = 3.3 if lora else 5.3
        box(ax, lx, 0.33, 0.16, 0.44, FROZEN, r=0.05)
        text(ax, lx + 0.3, 0.55, "conv layer" + ", frozen" * lora, 14, ha="left")
        if lora:
            box(ax, lx + 3.2, 0.33, 0.16, 0.44, LORA, r=0.05)
            text(ax, lx + 3.5, 0.55, "conv layer + LoRA", 14, ha="left")
        lx += 6.4 if lora else 2.6
        box(ax, lx - 0.1, 0.36, 0.38, 0.38, "#93a3b8", r=0.1)
        text(ax, lx + 0.09, 0.55, "↑", 13, "white", weight="bold")
        text(ax, lx + 0.45, 0.55, "up-sampling layer" + (", stays frozen" if lora else ""), 14, ha="left")
        if lora:
            text(ax, 8, 1.2, f"LoRA on {lit} of {len(slabs)} conv layers", 19, LORA, ease(t, 4.7, 4.9) * (1 - done),
                 "bold")
            text(ax, 8, 1.2, f"{len(slabs)} conv layers, rank 8:  train {n_lora:,} of {total:,} weights  "
                 f"({n_lora / total:.1%})", 17, alpha=done, weight="bold")
        else:
            text(ax, 8, 1.2, f"{total:,} weights", 19, weight="bold")

    animate("unet_lora" if lora else "unet", draw, 8.7 if lora else 4.6)


def unet_lora():
    unet(lora=True)


# ---------------------------------------------------------------- 4. training, step by step

def training_progress(base="duts"):
    rec = record(base)
    other = record("carvana")["iou"] if base == "duts" else None  # shown faintly for contrast
    probs, images = rec["probs"][:, :4] / 255, rec["images"][:4] / 255
    steps, last = np.array(SNAP_STEPS), len(SNAP_STEPS) - 1
    color, label = (DUTS, "DUTS") if base == "duts" else (CARVANA, "Carvana")
    cx, cy, cw, ch = 11.95, 1.0, 3.45, 2.7

    def px(step):
        return cx + step / 500 * cw

    def py(v):
        return cy + (v - 0.2) / 0.75 * ch

    def draw(ax, t):
        pos = min(t * FPS / 3, last)  # 3 frames from one snapshot to the next
        i = min(int(pos), last - 1)
        k = pos - i
        step, score = steps[i] + k * (steps[i + 1] - steps[i]), rec["iou"][i] + k * (rec["iou"][i + 1] - rec["iou"][i])
        text(ax, 0.45, 8.35, f"Training LoRA on the {label} base", 27, weight="bold", ha="left")
        text(ax, 0.45, 7.7, "4 of the 165 eval photos.  Cyan = what the model calls tooth", 16, GREY, ha="left")

        # the photos, with the prediction painted on
        p = (probs[i] + k * (probs[i + 1] - probs[i]))[..., None] * 0.6
        shown = images * (1 - p) + np.array(matplotlib.colors.to_rgb(TEETH)) * p
        for j, img in enumerate(shown):
            x, y = 0.45 + (j % 2) * 5.25, 3.963 - (j // 2) * 3.543
            ax.imshow(img, extent=(x, x + 5.12, y, y + 3.413), aspect="auto", interpolation="none")

        # step, score and the score so far
        text(ax, 11.3, 7.0, "step", 16, GREY, ha="left")
        text(ax, 11.3, 6.35, f"{step:.0f}", 40, weight="bold", ha="left")
        text(ax, 11.5 + 0.52 * len(f"{step:.0f}"), 6.28, "/ 500", 20, GREY, ha="left")
        text(ax, 11.3, 5.35, "IoU on the eval photos", 16, GREY, ha="left")
        text(ax, 11.3, 4.7, f"{score:.3f}", 40, color, weight="bold", ha="left")
        for v in (0.2, 0.4, 0.6, 0.8):
            ax.plot([cx, cx + cw], [py(v)] * 2, color="#e3e8ee", lw=1.2, zorder=0)
            text(ax, cx - 0.12, py(v), f"{v:.1f}", 13, GREY, ha="right")
        for s in (0, 250, 500):
            text(ax, px(s), cy - 0.3, str(s), 13, GREY)
        text(ax, cx + cw / 2, cy - 0.68, "step", 13, GREY)
        if other is not None:
            ax.plot(px(steps), py(other), color=CARVANA, lw=2, alpha=0.45)
            text(ax, px(500), py(other[-1]) - 0.3, "Carvana base", 13, GREY, ha="right")
        ax.plot(px(np.append(steps[:i + 1], step)), py(np.append(rec["iou"][:i + 1], score)), color=color, lw=3.5,
                solid_capstyle="round")
        ax.scatter([px(step)], [py(score)], s=110, color=color, edgecolor="white", linewidth=2, zorder=3)

    animate("training_progress" + "_carvana" * (base == "carvana"), draw, last * 3 / FPS, tol=30)


def training_progress_carvana():
    training_progress("carvana")


# ---------------------------------------------------------------- 5. merging

def merge():
    ym, ys = 5.5, 3.4  # height of the main path and of the LoRA side path
    captions = [(0.0, "While training: each conv layer is W plus a side path through A and B"),
                (2.0, "After training: multiply B · A once ..."),
                (3.8, "... and add it into W"),
                (5.6, "A plain conv layer again. The LoRA boxes are gone")]

    def draw(ax, t):
        join, rise, flash, done = ease(t, 2.0, 3.2), ease(t, 3.8, 4.8), ease(t, 4.6, 5.0), ease(t, 5.4, 6.0)
        text(ax, 0.8, 8.35, "Merge: fold B · A into W", 27, weight="bold", ha="left")
        text(ax, 0.8, 7.62, [c for s, c in captions if t >= s][-1], 16.5, GREY, ha="left")

        # main path: input -> W -> + -> output
        text(ax, 1.5, ym, "input", 17, weight="bold")
        text(ax, 14.5, ym, "output", 17, weight="bold")
        arrow(ax, (2.15, ym), (5.93, ym))
        arrow(ax, (10.07, ym), (13.75, ym))
        box(ax, 6.0, ym - 0.75, 4.0, 1.5, FROZEN, r=0.12)
        box(ax, 6.0, ym - 0.75, 4.0, 1.5, LORA, flash * (1 - done), r=0.12)  # flash when B @ A arrives
        text(ax, 8.0, ym, "W", 30, "white", 1 - flash, "bold")
        text(ax, 8.0, ym + 0.02, "W + B · A", 24, "white", flash * (1 - done), "bold")
        text(ax, 8.0, ym + 0.02, "W + B · A", 24, INK, done, "bold")
        text(ax, 8.0, ym + 1.05, "frozen", 15, GREY, 1 - rise)
        text(ax, 8.0, ym + 1.05, "one plain conv layer", 15, GREY, done)

        # side path: input -> A -> B -> +
        side = 1 - join
        for a, b in [((3.4, ym), (3.4, ys)), ((3.4, ys), (4.5, ys)), ((11.5, ys), (12.4, ys))]:
            ax.plot(*zip(a, b), color=GREY, lw=1.8, alpha=side)
        arrow(ax, (6.8, ys), (9.13, ys), alpha=side)
        arrow(ax, (12.4, ys), (12.4, ym - 0.33), alpha=side)
        ax.add_patch(plt.Circle((12.4, ym), 0.3, fc="white", ec=GREY, lw=1.8, alpha=side, zorder=3))
        text(ax, 12.4, ym + 0.02, "+", 20, GREY, side, "bold", zorder=4)
        text(ax, 8.0, ys + 0.28, "rank 8", 14, GREY, side)
        text(ax, 5.7, ys - 0.8, "trained", 15, LORA, side, "bold")
        text(ax, 10.3, ys - 0.8, "trained", 15, LORA, side, "bold")
        # A and B slide together into one B @ A box, which then rises into W
        xa, xb, y = 4.6 + 2.3 * join, 9.2 - 2.3 * join, ys + (ym - ys) * rise
        box(ax, xa, y - 0.45, 2.2, 0.9, LORA, 1 - flash, r=0.1, zorder=5)
        box(ax, xb, y - 0.45, 2.2, 0.9, LORA, 1 - flash, r=0.1, zorder=5)
        text(ax, xa + 1.1, y, "A", 22, "white", side, "bold", zorder=6)
        text(ax, xb + 1.1, y, "B", 22, "white", side, "bold", zorder=6)
        text(ax, 8.0, y, "B · A", 22, "white", ease(t, 2.9, 3.2) * (1 - flash), "bold", zorder=6)

        # what it costs
        for x, big, small in [(4.9, "0", "extra layers when you run it"),
                              (11.1, "0.00006", "IoU change in our 2000-step run")]:
            text(ax, x, 3.35, big, 38, LORA, done, "bold")
            text(ax, x, 2.55, small, 16, GREY, done)
        text(ax, 8.0, 1.2, "Same output, zero extra cost", 24, alpha=ease(t, 5.8, 6.3), weight="bold")

    animate("merge", draw, 6.4)


# ---------------------------------------------------------------- training recording (GPU)

def record(base):
    """Train LoRA r8 for 500 steps exactly like the notebooks; keep the predictions along the way."""
    path = f"{CACHE}/progress_{base}.npz"
    if os.path.exists(path):
        return np.load(path)
    import torch
    from lora_workshop import add_lora, load_teeth, load_unet, predict, train

    torch.manual_seed(0)
    train_x, train_y = load_teeth("train")
    eval_x, eval_y = load_teeth("eval")
    model = load_unet(base)
    add_lora(model, rank=8)
    probs, ious = [], []

    def snap():
        p = predict(model, eval_x)
        hit = p > 0.5
        ious.append(((hit & eval_y).sum() / (hit | eval_y).sum()).item())
        probs.append((p[:8] * 255).byte().cpu().numpy())
        model.train()

    def spy(steps, **_):  # stands in for the progress bar: look at the model before each step
        for s in steps:
            if s in SNAP_STEPS:
                snap()
            yield s
        snap()

    importlib.import_module("lora_workshop.train").tqdm = spy
    train(model, train_x, train_y, steps=500)
    np.savez_compressed(path, probs=np.stack(probs), iou=ious, images=eval_x[:8].permute(0, 2, 3, 1).cpu().numpy())
    return np.load(path)


VISUALS = {f.__name__: f for f in (lora_idea, rank_dial, unet, unet_lora, training_progress,
                                   training_progress_carvana, merge)}

if __name__ == "__main__":
    for name in sys.argv[1:] or VISUALS:
        VISUALS[name]()
