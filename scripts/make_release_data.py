"""Build teeth_dataset.zip for the GitHub release: 384x256 JPEG images + PNG masks,
renamed train_000.. / eval_000..; sources.csv maps them back to the DentalAI names.

usage: python scripts/make_release_data.py <work_dir>   (work_dir holds data_proc/ and splits/)
"""

import os
import sys
import zipfile

from PIL import Image

work = sys.argv[1]
out = os.path.join(work, "release", "teeth")
os.makedirs(f"{out}/images", exist_ok=True)
os.makedirs(f"{out}/masks", exist_ok=True)

rows = ["name,dentalai_source"]
for split, lst in (("train", "train_pool.txt"), ("eval", "eval.txt")):
    stems = open(f"{work}/splits/{lst}").read().split()
    names = []
    for i, stem in enumerate(stems):
        name = f"{split}_{i:03d}"
        img = Image.open(f"{work}/data_proc/img/{stem}.png").convert("RGB").resize((384, 256), Image.BOX)
        mask = Image.open(f"{work}/data_proc/tooth/{stem}.png").convert("L").resize((384, 256), Image.BOX)
        img.save(f"{out}/images/{name}.jpg", quality=95)
        mask.point(lambda v: 255 if v > 127 else 0).save(f"{out}/masks/{name}.png")
        names.append(name)
        rows.append(f"{name},{stem}")
    open(f"{out}/{split}.txt", "w").write("\n".join(names))
open(f"{out}/sources.csv", "w").write("\n".join(rows))

zpath = os.path.join(work, "release", "teeth_dataset.zip")
with zipfile.ZipFile(zpath, "w") as z:
    for dirpath, _, files in os.walk(out):
        for f in files:
            full = os.path.join(dirpath, f)
            z.write(full, os.path.relpath(full, os.path.dirname(out)))
print(zpath, os.path.getsize(zpath) / 2**20, "MB")
