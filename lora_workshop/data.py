"""Download the workshop files and load the teeth dataset."""

import os
import urllib.request
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

RELEASE = "https://github.com/K-prog/lora-unet-workshop/releases/download/v1.0"
CACHE = os.path.expanduser("~/.cache/lora_workshop")
# the fastest device this machine has: NVIDIA GPU, Apple GPU, or plain CPU
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def download(filename):
    """Download a release file once; return its local path."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, filename)
    if not os.path.exists(path):
        print(f"downloading {filename} ...")
        urllib.request.urlretrieve(f"{RELEASE}/{filename}", path + ".part")
        os.replace(path + ".part", path)  # an interrupted download never looks like the finished file
    return path


def load_teeth(split, n=None):
    """split "train" (500 images) or "eval" (165); n = keep only the first n (the list is shuffled).

    Returns images (N, 3, 256, 384) uint8 and masks (N, 256, 384) bool, on DEVICE.
    """
    root = os.path.join(CACHE, "teeth")
    if not os.path.exists(root):
        with zipfile.ZipFile(download("teeth_dataset.zip")) as z:
            z.extractall(CACHE)
    names = open(f"{root}/{split}.txt").read().split()[:n]
    images = np.stack([np.asarray(Image.open(f"{root}/images/{s}.jpg").convert("RGB")) for s in names])
    masks = np.stack([np.asarray(Image.open(f"{root}/masks/{s}.png")) > 0 for s in names])
    images = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
    return images.to(DEVICE), torch.from_numpy(masks).to(DEVICE)


def augment(images, masks):
    """Random flip, zoom/rotate/shift and brightness/contrast/tint.

    Returns images as floats in [0, 1] and masks as 0/1 class ids.
    """
    x = images.float() / 255
    y = masks.float().unsqueeze(1)
    b, dev = len(x), x.device

    # mirror half of the batch
    flip = (torch.rand(b, device=dev) < 0.5).view(b, 1, 1, 1)
    x = torch.where(flip, x.flip(-1), x)
    y = torch.where(flip, y.flip(-1), y)

    # zoom 0.75-1.25x, rotate +-15 degrees, shift +-15%
    zoom = torch.empty(b, device=dev).uniform_(0.75, 1.25)
    angle = torch.empty(b, device=dev).uniform_(-0.26, 0.26)
    shift = torch.empty(b, 2, device=dev).uniform_(-0.15, 0.15)
    cos, sin = torch.cos(angle) / zoom, torch.sin(angle) / zoom
    theta = torch.stack([torch.stack([cos, -sin, shift[:, 0]], 1),
                         torch.stack([sin, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    y = F.grid_sample(y, grid, mode="nearest", align_corners=False)

    # contrast, brightness, colour tint
    mean = x.mean((1, 2, 3), keepdim=True)
    contrast = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.75, 1.25)
    brightness = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.75, 1.25)
    tint = torch.empty(b, 3, 1, 1, device=dev).uniform_(-0.05, 0.05)
    x = ((x - mean) * contrast + mean) * brightness + tint
    return x.clamp(0, 1), y[:, 0].long()
