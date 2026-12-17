import json, numpy as np, random, sys
from PIL import Image
r = json.load(open("data_proc/stats.json"))
c = [x for x in r if min(x["w"], x["h"]) >= 600 and x["n_tooth"] >= 4 and x["tooth_frac"] > 0.05]
random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 0); s = random.sample(c, 24)
tiles = []
for x in s:
    im = np.asarray(Image.open(f"data_proc/img/{x['stem']}.png")).astype(float)
    m = np.asarray(Image.open(f"data_proc/tooth/{x['stem']}.png")) > 0
    im[m] = im[m] * 0.5 + np.array([0, 255, 255]) * 0.5
    tiles.append(Image.fromarray(im.astype(np.uint8)).resize((256, 168)))
g = Image.new("RGB", (256 * 6, 168 * 4))
for i, t in enumerate(tiles): g.paste(t, ((i % 6) * 256, (i // 6) * 168))
g.save("exp/grid.jpg", quality=85)
print([(x["n_tooth"], round(x["tooth_frac"], 2)) for x in s])
