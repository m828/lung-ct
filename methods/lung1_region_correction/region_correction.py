"""Lung1 experimental readout for a frozen, binary UNETR++ (PyTorch >=1.11).

No data, patient identifiers, thresholds or access to labels during inference.
Inputs are single-device FP32 tiles.  B,C,D,H,W and foreground channel 1.
"""
from contextlib import contextmanager
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

CELL = (1, 4, 4)
MODES = ("plain", "projected")


class Tap(NamedTuple):
    semantic: torch.Tensor  # decoder3.transp_conv output, before A2MS
    skip: torch.Tensor      # encoder1 output
    fine: torch.Tensor      # out1 input
    logits: torch.Tensor    # raw out1 output


class Scores(NamedTuple):
    p: torch.Tensor         # frozen foreground probability
    z: torch.Tensor         # two coarse logits for addition and removal
    h: torch.Tensor         # fine spatial logit


def pool(x):
    if x.ndim != 5 or x.shape[3] % 4 or x.shape[4] % 4:
        raise ValueError("Expected complete 1x4x4 cells")
    return F.avg_pool3d(x, kernel_size=CELL, stride=CELL)


def spread(x):
    return F.interpolate(x, scale_factor=CELL, mode="nearest")


def capacities(p):
    return torch.cat((1.0 - p, p), dim=1)


def amounts(p, y):
    """Soft missed and excess foreground per cell. Binary, full-res y only."""
    if p.shape != y.shape or p.shape[1] != 1:
        raise ValueError("Target must match B,1,D,H,W")
    if not bool(((y == 0) | (y == 1)).all()):
        raise ValueError("Expected binary 0/1 target after the original label transform")
    y = y.float()
    return pool(torch.cat(((1 - p) * y, p * (1 - y)), dim=1))


def _fraction(num, den):
    # This branch is only used at inference. Exact zeros have no available mass.
    ok = den > 0
    return torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)),
                       torch.zeros_like(num)).clamp(0, 1)


def route(w, priority, rates, mode):
    """Allocation fractions. Projected mode preserves each weighted cell mean."""
    if mode not in MODES:
        raise ValueError("Unknown readout")
    if w.shape != priority.shape or rates.shape != pool(w).shape:
        raise ValueError("Priority, capacity or rate shape mismatch")
    if mode == "plain":
        return 0.5 * (priority + spread(rates))
    desired = pool(w) * rates
    used = pool(w * priority)
    slack = pool(w * (1.0 - priority))
    down = _fraction(desired, used)
    up = _fraction(desired - used, slack)
    r = torch.where(spread((desired <= used).float()).bool(),
                    priority * spread(down),
                    priority + (1.0 - priority) * spread(up))
    return r.clamp(0, 1)


def readout(scores, mode):
    p, z, h = scores
    s = h.sigmoid()
    r = route(capacities(p), torch.cat((s, 1 - s), 1), z.sigmoid(), mode)
    # A removal can only consume original foreground, never newly added mass.
    return ((1.0 - p) * r[:, :1] + p * (1.0 - r[:, 1:])).clamp(0, 1)


def as_logits(q):
    """For the original pipeline which applies exactly one two-class softmax."""
    return torch.cat((1.0 - q, q), dim=1).clamp_min(1e-7).log()


class RegionCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        # 32 semantic + 16 fine + 2 statistics of p
        self.regional = nn.Sequential(
            nn.Conv3d(50, 16, 1, bias=False), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv3d(16, 16, 3, padding=1, groups=16, bias=False),
            nn.GroupNorm(4, 16), nn.SiLU(), nn.Conv3d(16, 2, 1))
        self.offset = nn.Conv3d(32, 1, 1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def forward(self, tap):
        sem, skip, fine, logits = (x.detach().float() for x in tap)
        if logits.ndim != 5 or logits.shape[1] != 2:
            raise ValueError("Expected two raw out1 logits")
        b, _, d, h, w = logits.shape
        if skip.shape != fine.shape or fine.shape != (b, 16, d, h, w):
            raise ValueError("Expected matching 16-channel fine features")
        if sem.shape != (b, 32, d, h // 4, w // 4):
            raise ValueError("Expected 32-channel semantic features at 1x4x4 scale")
        p = logits.softmax(1)[:, 1:]
        z = self.regional(torch.cat((sem, pool(fine), pool(p), pool(p * (1.0 - p))), 1))
        h_fg = (logits[:, 1:] - logits[:, :1]) + self.offset(torch.cat((skip, fine), 1))
        return Scores(p, z, h_fg)


def losses(scores, y):
    """Shared training, independent of the choice of inference readout."""
    p, z, h = scores
    target = amounts(p, y)
    capacity = pool(capacities(p))
    # Stable weighted BCE, with no division on empty cells.
    regional = (target * F.softplus(-z) +
                (capacity - target).clamp_min(0) * F.softplus(z)).sum(1).mean()
    spatial = F.binary_cross_entropy_with_logits(h, y.float())
    return regional, spatial


def _check_net(net):
    if net.training or getattr(net, "do_ds", True):
        raise ValueError("Expected A.eval() with do_ds=False")
    if any(p.requires_grad for p in net.parameters()):
        raise ValueError("Freeze all parameters in A before capture")


@contextmanager
def _tap(net, on_output):
    """One scoped hook set per model. No concurrent or DataParallel forwards."""
    _check_net(net)
    buf, handles = {}, []
    def save(key):
        def hook(mod, args, out):
            if key in buf:
                raise RuntimeError("Feature tapped twice before out1")
            buf[key] = out.detach().clone()
        return hook
    def final(mod, args, out):
        if set(buf) != {"semantic", "skip"}:
            raise RuntimeError("Missing encoder1 or decoder3.transp_conv")
        t = Tap(buf["semantic"], buf["skip"], args[0].detach(), out.detach())
        buf.clear()
        return on_output(t)
    try:
        handles.append(net.encoder1.register_forward_hook(save("skip")))
        handles.append(net.decoder3.transp_conv.register_forward_hook(save("semantic")))
        handles.append(net.out1.register_forward_hook(final))
        yield
        if buf:
            raise RuntimeError("Incomplete tile")
    finally:
        for handle in handles:
            handle.remove()
        buf.clear()


@torch.no_grad()
def capture(net, x):
    """Run A once. No label enters the network. Use torch.no_grad, not inference_mode."""
    taps = []
    with _tap(net, taps.append):
        raw = net(x)
    if len(taps) != 1 or not isinstance(raw, torch.Tensor) or not torch.equal(raw, taps[0].logits):
        raise RuntimeError("Expected one unmodified out1 return")
    return taps[0]


@contextmanager
def inference(net, head, mode):
    """Wrap the existing single-device sliding-window call; bypass has no hooks."""
    _check_net(net)
    if mode == "bypass":
        with torch.no_grad():
            yield
        return
    if mode not in MODES or head.training:
        raise ValueError("Expected head.eval() and an approved readout")
    calls = [0]
    def replace(t):
        calls[0] += 1
        return as_logits(readout(head(t), mode))
    with torch.no_grad(), _tap(net, replace):
        yield
    if calls[0] == 0:
        raise RuntimeError("No tile hit the output hook")


def new_optimizer(head):
    return torch.optim.AdamW(head.parameters(), lr=1e-3, betas=(0.9, 0.999),
                             eps=1e-8, weight_decay=1e-4)


def train_step(net, head, optimizer, x, y):
    """One FP32 update on already augmented data. y is the full-resolution label."""
    if not head.training or x.dtype != torch.float32:
        raise ValueError("Expected head.train() and FP32 CT")
    if isinstance(y, (list, tuple)):
        y = y[0]
    optimizer.zero_grad(set_to_none=True)
    scores = head(capture(net, x))
    lr, ls = losses(scores, y)
    loss = lr + ls
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Nonfinite loss")
    loss.backward()
    gradients = [p.grad for p in head.parameters()]
    if any(g is None for g in gradients):
        raise RuntimeError("Disconnected head parameter")
    if not bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all()):
        raise FloatingPointError("Nonfinite head gradient")
    optimizer.step()
    return {"regional": lr.item(), "spatial": ls.item(), "total": loss.item()}
