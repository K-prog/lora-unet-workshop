import math, torch, torch.nn as nn


class LoRAConv2d(nn.Module):
    """y = conv(x) + (alpha/r) * B(A(x)).  A: k x k conv in->r, B: 1x1 conv r->out (zero init)."""

    def __init__(self, base: nn.Conv2d, r: int, alpha: float):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        for p in base.parameters():
            p.requires_grad_(False)
        self.A = nn.Conv2d(base.in_channels, r, base.kernel_size, base.stride, base.padding, bias=False)
        self.B = nn.Conv2d(r, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.scale * self.B(self.A(x))

    @torch.no_grad()
    def merged(self) -> nn.Conv2d:
        # delta_W[o, i, kh, kw] = sum_r B[o, r] * A[r, i, kh, kw]
        dw = torch.einsum("or,rihw->oihw", self.B.weight[:, :, 0, 0], self.A.weight) * self.scale
        conv = nn.Conv2d(self.base.in_channels, self.base.out_channels, self.base.kernel_size,
                         self.base.stride, self.base.padding, bias=self.base.bias is not None)
        conv.weight.copy_(self.base.weight + dw)
        if self.base.bias is not None:
            conv.bias.copy_(self.base.bias)
        return conv.to(self.base.weight.device)


class LoRAConv2dFused(nn.Module):
    """Same maths, textbook form: W_eff = W + (alpha/r) * B @ A, then ONE conv.
    A: (r, in*k*k), B: (out, r) zero-init -> starts exactly at the base model."""

    def __init__(self, base: nn.Conv2d, r: int, alpha: float):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        for p in base.parameters():
            p.requires_grad_(False)
        fan_in = base.in_channels * base.kernel_size[0] * base.kernel_size[1]
        self.A = nn.Parameter(torch.empty(r, fan_in))
        self.B = nn.Parameter(torch.zeros(base.out_channels, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def delta(self):
        return (self.B @ self.A).view_as(self.base.weight) * self.scale

    def forward(self, x):
        w = self.base.weight + self.delta()
        return nn.functional.conv2d(x, w, self.base.bias, self.base.stride, self.base.padding)

    @torch.no_grad()
    def merged(self) -> nn.Conv2d:
        conv = nn.Conv2d(self.base.in_channels, self.base.out_channels, self.base.kernel_size,
                         self.base.stride, self.base.padding, bias=self.base.bias is not None)
        conv.weight.copy_(self.base.weight + self.delta())
        if self.base.bias is not None:
            conv.bias.copy_(self.base.bias)
        return conv.to(self.base.weight.device)


def inject_lora(model: nn.Module, r: int, alpha: float, target=lambda name, m: True, impl="fused"):
    """Replace every matching nn.Conv2d with a LoRA wrapper. Returns list of wrapped names."""
    cls = LoRAConv2dFused if impl == "fused" else LoRAConv2d
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d) and target(n, m)]
    for n in names:
        parent = model.get_submodule(n.rsplit(".", 1)[0]) if "." in n else model
        child = n.rsplit(".", 1)[-1]
        setattr(parent, child, cls(getattr(parent, child), r, alpha))
    return names


def merge_lora(model: nn.Module):
    for n, m in list(model.named_modules()):
        if isinstance(m, (LoRAConv2d, LoRAConv2dFused)):
            parent = model.get_submodule(n.rsplit(".", 1)[0]) if "." in n else model
            setattr(parent, n.rsplit(".", 1)[-1], m.merged())
    return model
