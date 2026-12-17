"""Score label quality with out-of-fold curator predictions, then write the final splits."""
import json, random
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

ROOT = "/workspace/lora_workshop"
stats = {r["stem"]: r for r in json.load(open(f"{ROOT}/data_proc/stats.json"))}
rows = []
for fold, pred in (("A", "curB_on_A"), ("B", "curA_on_B")):
    stems = [s.strip() for s in open(f"{ROOT}/splits/cur_{fold}.txt") if s.strip()]
    P = np.load(f"{ROOT}/preds/{pred}.npy")
    for s, p in zip(stems, P):
        y = np.asarray(Image.open(f"{ROOT}/data_proc/tooth/{s}.png")) > 0
        pd = p > 127
        iou = (pd & y).sum() / max((pd | y).sum(), 1)
        # confident tooth pixels far (>4px) from any label -> probably unlabeled teeth
        missed = ((p > 230) & ~binary_dilation(y, iterations=4)).sum() / max(y.sum(), 1)
        # labeled pixels the model is confident are NOT tooth -> sloppy/over-painted labels
        extra = ((p < 25) & y).sum() / max(y.sum(), 1)
        rows.append(dict(stats[s], iou=float(iou), missed=float(missed), extra=float(extra)))

json.dump(rows, open(f"{ROOT}/data_proc/curation.json", "w"))
iou = np.array([r["iou"] for r in rows]); mis = np.array([r["missed"] for r in rows]); ex = np.array([r["extra"] for r in rows])
for q in (5, 10, 25, 50, 75):
    print(f"p{q}: iou={np.percentile(iou, q):.3f} missed={np.percentile(mis, q):.3f} extra={np.percentile(ex, q):.3f}")

clean = [r for r in rows if r["iou"] >= 0.70 and r["missed"] <= 0.15 and r["extra"] <= 0.15]
print("clean", len(clean), "of", len(rows))

ev = sorted(r["stem"] for r in clean if r["split"] in ("valid", "test"))
tr = [r for r in clean if r["split"] == "train"]
# quality rank for train: label agreement first, resolution/sharpness as tie-breakers
tr.sort(key=lambda r: -(r["iou"] - r["missed"] - r["extra"] + 0.02 * np.log(min(r["w"], r["h"])) + 0.01 * np.log1p(r["sharp"])))
pool = [r["stem"] for r in tr[:500]]
random.seed(0); random.shuffle(pool)  # random order so --n_train N is a random subset
open(f"{ROOT}/splits/eval.txt", "w").write("\n".join(ev))
open(f"{ROOT}/splits/train_pool.txt", "w").write("\n".join(pool))
open(f"{ROOT}/splits/rejected.txt", "w").write("\n".join(
    f"{r['stem']} iou={r['iou']:.2f} missed={r['missed']:.2f} extra={r['extra']:.2f}"
    for r in sorted(rows, key=lambda r: r["iou"]) if r not in clean))
print("eval", len(ev), "train_pool", len(pool), "train clean total", len(tr))
