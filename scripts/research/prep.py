"""Render supervisely polygons -> tooth/caries masks at W x H, plus per-image quality stats."""
import json, glob, os, sys
import numpy as np
from PIL import Image, ImageDraw
from concurrent.futures import ProcessPoolExecutor

RAW = "/workspace/lora_workshop/data_raw"
OUT = "/workspace/lora_workshop/data_proc"
W, H = 512, 336

def proc(args):
    split, annf = args
    name = os.path.basename(annf)[:-5]
    d = json.load(open(annf))
    ow, oh = d["size"]["width"], d["size"]["height"]
    img = Image.open(f"{RAW}/{split}/img/{name}").convert("RGB")
    if img.size != (ow, oh):
        ow, oh = img.size
    sx, sy = W / ow, H / oh
    tooth = Image.new("L", (W, H), 0); car = Image.new("L", (W, H), 0)
    n_tooth = n_def = 0
    for o in d["objects"]:
        if o["geometryType"] != "polygon":
            continue
        ext = [(x * sx, y * sy) for x, y in o["points"]["exterior"]]
        if len(ext) < 3:
            continue
        tgt = tooth if o["classTitle"] == "Tooth" else car
        ImageDraw.Draw(tgt).polygon(ext, fill=1)
        for hole in o["points"].get("interior", []):
            if len(hole) >= 3:
                ImageDraw.Draw(tgt).polygon([(x * sx, y * sy) for x, y in hole], fill=0)
        if o["classTitle"] == "Tooth": n_tooth += 1
        else: n_def += 1
    stem = f"{split}_{os.path.splitext(name)[0]}"
    img.resize((W, H), Image.BICUBIC).save(f"{OUT}/img/{stem}.png")
    t = np.array(tooth); c = np.array(car)
    Image.fromarray(t * 255).save(f"{OUT}/tooth/{stem}.png")
    Image.fromarray(c * 255).save(f"{OUT}/caries/{stem}.png")
    gray = np.asarray(img.convert("L").resize((W, H)), dtype=np.float32)
    lap = np.abs(gray[1:-1, 1:-1] * 4 - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]).var()
    return dict(stem=stem, split=split, w=ow, h=oh, n_tooth=n_tooth, n_def=n_def,
                tooth_frac=float(t.mean()), sharp=float(lap), aspect=ow / oh)

if __name__ == "__main__":
    for s in ("img", "tooth", "caries"):
        os.makedirs(f"{OUT}/{s}", exist_ok=True)
    jobs = [(s, f) for s in ("train", "valid", "test") for f in sorted(glob.glob(f"{RAW}/{s}/ann/*.json"))]
    with ProcessPoolExecutor(64) as ex:
        rows = list(ex.map(proc, jobs, chunksize=8))
    json.dump(rows, open(f"{OUT}/stats.json", "w"))
    print(len(rows), "done")
