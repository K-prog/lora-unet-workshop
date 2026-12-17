"""Curator folds (cur_A/cur_B) from the filtered candidates, and the DUTS image list."""
import json, os, random

r = json.load(open("data_proc/stats.json"))
c = [x["stem"] for x in r if min(x["w"], x["h"]) >= 600 and x["n_tooth"] >= 4 and x["tooth_frac"] > 0.05]
random.seed(0)
random.shuffle(c)
open("splits/cur_A.txt", "w").write("\n".join(c[:len(c) // 2]))
open("splits/cur_B.txt", "w").write("\n".join(c[len(c) // 2:]))
open("splits/duts_train.txt", "w").write("\n".join(f[:-4] for f in sorted(os.listdir("duts/img"))))
