import json, glob, sys
d = sys.argv[1] if len(sys.argv) > 1 else "runs/main"
for f in sorted(glob.glob(f"{d}/*.json")):
    r = json.load(open(f))
    print(f"{r['name']:18s} iou={r['iou']:.4f} trainable={r['trainable']:>9d} ({r['trainable_pct']:6.2f}%) "
          f"n={r['n_train_imgs']:3d} steps={r['steps']:4d} secs={r['secs']:5.0f} mem={r['peak_mem_gb']:.1f}GB")
