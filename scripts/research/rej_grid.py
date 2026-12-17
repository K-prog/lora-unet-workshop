"""Grid of rejected images: label in cyan, curator prediction outline in red."""
import json, numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

ROOT = "/workspace/lora_workshop"
preds = {}
for fold, pred in (("A", "curB_on_A"), ("B", "curA_on_B")):
    stems = [s.strip() for s in open(f"{ROOT}/splits/cur_{fold}.txt") if s.strip()]
    for s, p in zip(stems, np.load(f"{ROOT}/preds/{pred}.npy")):
        preds[s] = p
rej = [l.split()[0] for l in open(f"{ROOT}/splits/rejected.txt")]
pick = rej[::max(len(rej) // 24, 1)][:24]
tiles = []
for s in pick:
    im = np.asarray(Image.open(f"{ROOT}/data_proc/img/{s}.png")).astype(float)
    y = np.asarray(Image.open(f"{ROOT}/data_proc/tooth/{s}.png")) > 0
    pd = preds[s] > 127
    im[y] = im[y] * 0.55 + np.array([0, 255, 255]) * 0.45
    edge = pd & ~binary_erosion(pd, iterations=2)
    im[edge] = [255, 0, 0]
    tiles.append(Image.fromarray(im.astype(np.uint8)).resize((256, 168)))
g = Image.new("RGB", (256 * 6, 168 * 4))
for i, t in enumerate(tiles):
    g.paste(t, ((i % 6) * 256, (i // 6) * 168))
g.save(f"{ROOT}/exp/rejected_grid.jpg", quality=85)
