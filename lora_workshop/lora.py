"""LoRA for convolution layers.

Keep the pretrained weight W frozen and learn a small update:  W_new = W + B @ A
B is (out x rank) and A is (rank x in). With a small rank they hold far fewer numbers than W.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRAConv2d(nn.Module):
    """A frozen nn.Conv2d plus a trainable low-rank update B @ A."""

    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        out_ch = base.out_channels
        in_size = base.in_channels * base.kernel_size[0] * base.kernel_size[1]  # one row of W
        # B starts at zero -> B @ A = 0, so training starts from exactly the pretrained model
        self.A = nn.Parameter(torch.empty(rank, in_size, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(out_ch, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def delta(self):
        """The learned change to W, in the conv weight's shape."""
        return (self.B @ self.A).view_as(self.base.weight)

    def forward(self, x):
        w = self.base.weight + self.delta()
        return F.conv2d(x, w, self.base.bias, self.base.stride, self.base.padding)


def add_lora(model, rank):
    """Freeze the model and wrap every Conv2d with LoRA. Returns the wrapped layer names."""
    model.requires_grad_(False)
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    for name in names:
        parent, child = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), child, LoRAConv2d(model.get_submodule(name), rank))
    return names


@torch.no_grad()
def merge_lora(model):
    """Add each B @ A into its W and put the plain conv back: no extra cost at inference."""
    for name, m in list(model.named_modules()):
        if isinstance(m, LoRAConv2d):
            m.base.weight += m.delta()
            parent, child = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), child, m.base)


def lora_state_dict(model):
    """The adapter to ship: A, B and the BatchNorm running stats (they change on the new images)."""
    return {k: v for k, v in model.state_dict().items()
            if k.endswith((".A", ".B", "running_mean", "running_var"))}


def count_params(model):
    """(trainable, total) number of weights."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
