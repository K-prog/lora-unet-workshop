"""Load a pretrained UNet, train it, and measure it."""

import math
import time

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .data import DEVICE, augment, download
from .unet import UNet

# half precision for speed: bfloat16, or float16 (+ loss scaling) on older NVIDIA GPUs like Colab's T4
OLD_GPU = DEVICE == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False)
AMP = dict(device_type=DEVICE, dtype=torch.float16 if OLD_GPU else torch.bfloat16, enabled=DEVICE != "cpu")


def load_unet(weights):
    """weights: "carvana", "duts" or None (random)."""
    model = UNet()
    if weights:
        state = torch.load(download(f"unet_{weights}.pth"), map_location="cpu")
        state.pop("mask_values", None)  # extra key in milesial's Carvana file
        model.load_state_dict(state)
    # channels_last: a memory layout that makes convolutions faster on GPU
    return model.to(DEVICE, memory_format=torch.channels_last)


def loss_fn(logits, target):
    """Cross-entropy (each pixel) + Dice (overlap of the whole mask)."""
    ce = F.cross_entropy(logits, target)
    prob = logits.softmax(1)[:, 1]
    t = target.float()
    dice = 1 - (2 * (prob * t).sum((1, 2)) + 1) / (prob.sum((1, 2)) + t.sum((1, 2)) + 1)
    return ce + dice.mean()


def train(model, images, masks, steps, lr=3e-3):
    """Train the weights that have requires_grad=True. Returns the loss of each step."""
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    # lr: warm up over 100 steps (fewer in a short run), then cosine decay to 0
    warmup = min(100, steps / 5)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    # float16 can underflow small gradients: the scaler multiplies the loss up first
    scaler = torch.amp.GradScaler(enabled=OLD_GPU)

    model.train()
    losses = []
    start = time.time()
    for _ in tqdm(range(steps), desc="training"):
        idx = torch.randint(0, len(images), (8,), device=images.device)  # random batch of 8
        x, y = augment(images[idx], masks[idx])
        with torch.autocast(**AMP):
            logits = model(x)
        loss = loss_fn(logits.float(), y)

        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses.append(loss.item())
    print(f"done in {time.time() - start:.0f}s")
    return losses


@torch.no_grad()
def predict(model, images):
    """Tooth probability for each pixel, (N, H, W) in [0, 1]."""
    model.eval()
    out = []
    for i in range(0, len(images), 16):
        with torch.autocast(**AMP):
            out.append(model(images[i:i + 16].float() / 255).float().softmax(1)[:, 1])
    return torch.cat(out)


def iou(model, images, masks):
    """Intersection over union of predicted and true tooth pixels, over all images."""
    pred = predict(model, images) > 0.5
    return ((pred & masks).sum() / (pred | masks).sum()).item()
