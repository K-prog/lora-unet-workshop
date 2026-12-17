import argparse, json, os, sys, time, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

ROOT = "/workspace/lora_workshop"
sys.path.insert(0, f"{ROOT}/code/unet"); sys.path.insert(0, f"{ROOT}/exp")
from unet import UNet
from lora import inject_lora, merge_lora, LoRAConv2d

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--mode", default="lora", choices=["zeroshot", "full", "scratch", "head", "lora", "bn"])
p.add_argument("--rank", type=int, default=8)
p.add_argument("--alpha", type=float, default=None)  # default = rank
p.add_argument("--targets", default="all")  # all | encoder | decoder | bottleneck | no1x1
p.add_argument("--bn", default="stats", choices=["frozen", "stats", "train"])
p.add_argument("--train_list", default=f"{ROOT}/splits/train_pool.txt")
p.add_argument("--eval_list", default=f"{ROOT}/splits/eval.txt")
p.add_argument("--n_train", type=int, default=0)  # 0 = all of train_list (taken in list order)
p.add_argument("--steps", type=int, default=2000)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--lr", type=float, default=None)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--init", default=f"{ROOT}/exp/unet_carvana.pth")
p.add_argument("--save_pred", default="")  # path: save eval probabilities (npy, uint8)
p.add_argument("--out", default=f"{ROOT}/runs")
p.add_argument("--W", type=int, default=384)
p.add_argument("--H", type=int, default=256)
p.add_argument("--train_root", default=f"{ROOT}/data_proc")
p.add_argument("--train_mask_dir", default="tooth")
p.add_argument("--train_ext", default=".png")
p.add_argument("--impl", default="branch", choices=["branch", "fused"])
p.add_argument("--save_ckpt", default="")  # save final (merged) state_dict here
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda"
os.makedirs(a.out, exist_ok=True)


def _rd(path):
    return Image.open(path)


def load(lst, n=0, root=f"{ROOT}/data_proc", mask_dir="tooth", ext=".png"):
    from concurrent.futures import ThreadPoolExecutor
    stems = [s.strip() for s in open(lst) if s.strip()]
    if n: stems = stems[:n]
    size = (a.W, a.H)
    with ThreadPoolExecutor(32) as ex:
        X = np.stack(list(ex.map(lambda s: np.asarray(_rd(f"{root}/img/{s}{ext}").convert("RGB").resize(size, Image.BOX)), stems)))
        Y = np.stack(list(ex.map(lambda s: np.asarray(_rd(f"{root}/{mask_dir}/{s}.png").convert("L").resize(size, Image.BOX)) > 127, stems)))
    X = torch.from_numpy(X).permute(0, 3, 1, 2).to(dev); Y = torch.from_numpy(Y).to(dev)
    if X.shape[-2:] != (a.H, a.W):
        X = F.interpolate(X.float(), (a.H, a.W), mode="area").round().clamp(0, 255).byte()
        Y = F.interpolate(Y[:, None].float(), (a.H, a.W), mode="area")[:, 0] > 0.5
    return stems, X.contiguous(memory_format=torch.channels_last), Y


tr_stems, Xtr, Ytr = (load(a.train_list, a.n_train, a.train_root, a.train_mask_dir, a.train_ext)
                      if a.mode != "zeroshot" else ([], None, None))
ev_stems, Xev, Yev = load(a.eval_list)

model = UNet(3, 2, bilinear=False)
if a.mode != "scratch":
    sd = torch.load(a.init, map_location="cpu"); sd.pop("mask_values", None)
    model.load_state_dict(sd)
model.to(dev).to(memory_format=torch.channels_last)
n_total = sum(p.numel() for p in model.parameters())

# ---- choose what is trainable ----
TGT = {
    "all": lambda n, m: True,
    "encoder": lambda n, m: n.startswith(("inc", "down")),
    "decoder": lambda n, m: n.startswith(("up", "outc")),
    "bottleneck": lambda n, m: n.startswith(("down3", "down4", "up1")),
    "no1x1": lambda n, m: m.kernel_size != (1, 1),
}
if a.mode in ("full", "scratch"):
    lr = a.lr or 3e-4
elif a.mode == "head":
    for p_ in model.parameters(): p_.requires_grad_(False)
    for p_ in model.outc.parameters(): p_.requires_grad_(True)
    lr = a.lr or 1e-3
elif a.mode == "bn":
    for p_ in model.parameters(): p_.requires_grad_(False)
    lr = a.lr or 1e-3
elif a.mode == "lora":
    for p_ in model.parameters(): p_.requires_grad_(False)
    wrapped = inject_lora(model, a.rank, a.alpha or a.rank, TGT[a.targets], a.impl)
    model.to(dev).to(memory_format=torch.channels_last)
    lr = a.lr or 1e-3
else:
    for p_ in model.parameters(): p_.requires_grad_(False)
    lr = 0
if a.mode in ("lora", "head", "bn") and a.bn == "train" or a.mode == "bn":
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            for p_ in m.parameters(): p_.requires_grad_(True)
params = [p_ for p_ in model.parameters() if p_.requires_grad]
n_train_params = sum(p_.numel() for p_ in params)


def set_train():
    model.train()
    if a.mode in ("lora", "head", "bn") and a.bn == "frozen":
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d): m.eval()


def augment(x, y):
    # x uint8 [B,3,H,W], y bool [B,H,W] -> float
    x = x.float() / 255; y = y.float().unsqueeze(1)
    B, _, H, W = x.shape
    flip = torch.rand(B, device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x); y = torch.where(flip[:, None, None, None], y.flip(-1), y)
    # random scale/translate/rotate via affine grid
    s = torch.empty(B, device=dev).uniform_(0.75, 1.25); th = torch.empty(B, device=dev).uniform_(-0.26, 0.26)
    tx, ty = torch.empty(2, B, device=dev).uniform_(-0.15, 0.15)
    A = torch.stack([torch.stack([torch.cos(th) / s, -torch.sin(th) / s, tx], 1),
                     torch.stack([torch.sin(th) / s, torch.cos(th) / s, ty], 1)], 1)
    g = F.affine_grid(A, x.shape, align_corners=False)
    x = F.grid_sample(x, g, mode="bilinear", padding_mode="reflection", align_corners=False)
    y = F.grid_sample(y, g, mode="nearest", padding_mode="zeros", align_corners=False)
    # color jitter
    br = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.75, 1.25); ct = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.75, 1.25)
    m = x.mean((1, 2, 3), keepdim=True); x = ((x - m) * ct + m) * br
    x = x + torch.empty(B, 3, 1, 1, device=dev).uniform_(-0.05, 0.05)
    return x.clamp(0, 1), y[:, 0].long()


def dice_loss(logits, y):
    pr = logits.softmax(1)[:, 1]; y = y.float()
    return 1 - (2 * (pr * y).sum((1, 2)) + 1) / (pr.sum((1, 2)) + y.sum((1, 2)) + 1)


@torch.no_grad()
def evaluate(save=False):
    model.eval(); I = U = 0; per = []; probs = []
    for i in range(0, len(Xev), 16):
        x = Xev[i:i + 16].float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pr = model(x).float().softmax(1)[:, 1]
        pd = pr > 0.5; y = Yev[i:i + 16]
        inter = (pd & y).sum((1, 2)).float(); uni = (pd | y).sum((1, 2)).float()
        I += inter.sum().item(); U += uni.sum().item()
        per += ((inter + 1) / (uni + 1)).tolist()
        if save: probs.append((pr * 255).byte().cpu().numpy())
    if save: np.save(a.save_pred, np.concatenate(probs))
    return I / U, float(np.mean(per))


hist = []
t0 = time.time()
if a.mode != "zeroshot" and n_train_params > 0 or a.mode == "zeroshot" and False:
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4 if a.mode in ("full", "scratch") else 0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    set_train()
    N = len(Xtr)
    for step in range(a.steps):
        idx = torch.randint(0, N, (a.bs,), device=dev)
        x, y = augment(Xtr[idx], Ytr[idx])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = model(x)
        lo = lo.float()
        loss = F.cross_entropy(lo, y) + dice_loss(lo, y).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if (step + 1) % max(a.steps // 10, 1) == 0 or step == 0:
            iou, miou = evaluate(); set_train()
            hist.append(dict(step=step + 1, loss=loss.item(), iou=iou, miou=miou, t=time.time() - t0))
            print(json.dumps(hist[-1]), flush=True)
elif a.mode == "bn" and False:
    pass

merged_ok = None
if a.mode == "lora":
    # verify merge equivalence
    iou_pre, _ = evaluate()
    merge_lora(model); model.to(dev)
    iou_post, _ = evaluate()
    merged_ok = abs(iou_pre - iou_post)
iou, miou = evaluate(save=bool(a.save_pred))
if a.save_ckpt:
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, a.save_ckpt)
res = dict(vars(a), lr_used=lr, n_train_imgs=len(tr_stems), n_eval=len(ev_stems), trainable=n_train_params, total=n_total,
           trainable_pct=100 * n_train_params / n_total, adapter_mb=n_train_params * 4 / 2**20, iou=iou, miou=miou,
           merge_delta=merged_ok, hist=hist, secs=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30)
json.dump(res, open(f"{a.out}/{a.name}.json", "w"), indent=1)
print("FINAL", a.name, f"iou={iou:.4f} miou={miou:.4f} trainable={n_train_params} ({res['trainable_pct']:.2f}%) secs={res['secs']:.0f}")
