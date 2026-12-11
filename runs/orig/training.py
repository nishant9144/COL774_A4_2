# COL774 A4.2 part (c): make GenderInception (InceptionV3) sparse on CelebA.
#
# usage: python training.py input_path output_path ['{"key": value, ...}']
#
# input_path is the Kaggle dataset directory (train.npz, public_test.npz,
# model.py, base_model.pt). Writes sparse_model.pt and progress.json (history
# for the report) to output_path. The optional JSON argument overrides CFG.
#
# Method (starting from base_model.pt):
#  1. Shrink phase (hinge_epochs): hinge loss on head[-1] + soft-threshold
#     shrink of every conv/linear weight after each step, with spatial-resolution
#     scaling on conv layers, L1 slimming on BatchNorm gains gamma (to break
#     BN scale invariance), momentum clearing on zero weights, and end-of-epoch
#     freezing + exact zero/constant cascade & head bias folding.
#  2. Snap + fine-tune stages (snap_targets): zero the smallest surviving
#     BatchNorm-scaled weights to hit progressively smaller K targets, run the
#     exact forward/backward cascade & constant folding, fine-tune only the
#     unmasked weights without weight shrink (blending hinge loss with teacher
#     logit distillation from base_model.pt), and recalibrate BatchNorm stats;
#     a stage that ends below target_acc gets rescue_epochs more fine-tuning.
# After every checkpoint, public_test.npz is scored as check_part_c.py does and
# the sparsest model with public accuracy >= target_acc is saved atomically.
# When the head reads a single pooled channel and its decision is one threshold
# on it, the checkpoint is scored and saved with an equivalent 3-weight head.

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.inception import BasicConv2d

START = time.time()

CFG = {
    "batch_size": 128,
    "lr": 0.01,                 # Stage 1 SGD (Nesterov momentum), cosine decay to lr_min
    "lr_min": 5e-4,             # positive floor so the shrink threshold stays active
    "momentum": 0.9,
    "lam_head": 1e-4,           # 1-norm margin shrink of the SVM head
    "lam_hidden": 5e-3,         # base 1-norm shrink of hidden conv/linear weights
    "res_power": 0.25,          # scale conv shrink by max(1, H*W / 169) ** res_power
    "lam_bn": 1e-3,             # 1-norm shrink of BatchNorm gamma (channel slimming)
    "hinge_epochs": 10,
    # Stage 2: snap dust -> cascade & fold -> unpenalized (hinge + KD) fine-tuning
    "snap_targets": [16000, 10000, 6500, 4500, 3200, 2300, 1700,
                     1400, 1150, 950, 800, 680, 580, 500, 430],
    "snap_epochs": 4,
    "snap_lr": 3e-3,
    "rescue_epochs": 3,         # extra fine-tuning (lr / 2) when a stage ends below target_acc
    "compact_head": True,       # save a provably equivalent 3-weight head when possible
    "block_min": 8,             # minimum weights kept per block when snapping
    "kd_weight": 0.5,           # blend of teacher logit distillation during Stage 2
    "kd_temp": 2.0,
    "bn_recal_batches": 80,     # batches of train.npz to refresh BN running stats
    # legacy gradual magnitude pruning (only used when stages > 0)
    "stages": 0,
    "epochs_per_stage": 5,
    "final_sparsity": 0.997,
    "layer_floor": 0.2,
    "finetune_epochs": 0,
    "target_acc": 0.975,        # public-private gap has std ~0.16 points: 0.975 is ~3 std above 0.97
    "train_fraction": 1.0,
    "budget_hours": 11.0,       # Kaggle sessions end at 12 h
    "seed": 0,
}


def load_npz(path):
    with np.load(path) as f:
        return f["x"], f["y"].astype(np.float32)


def batches(x, y, bs, device, shuffle, rng=None, flip=False, fraction=1.0, teacher=None):
    # uint8 NHWC images -> float NCHW in [0, 1]; optionally yield paired teacher logits
    n = len(y)
    idx = rng.permutation(n)[:max(1, int(n * fraction))] if shuffle else np.arange(n)
    for s in range(0, len(idx), bs):
        j = np.sort(idx[s:s + bs]) if shuffle else idx[s:s + bs]
        xb = torch.from_numpy(x[j]).to(device, non_blocking=True)
        xb = xb.permute(0, 3, 1, 2).float().div_(255)
        flips = None
        if flip:
            flips = torch.rand(len(j), device=device) < 0.5
            xb[flips] = xb[flips].flip(3)
        yb = torch.from_numpy(y[j]).to(device)
        if teacher is None:
            yield xb, yb, None
        else:
            t0 = torch.from_numpy(teacher[0][j]).to(device)
            if flips is not None:
                t1 = torch.from_numpy(teacher[1][j]).to(device)
                t0 = torch.where(flips, t1, t0)
            yield xb, yb, t0


@torch.no_grad()
def precompute_teacher(model, x, device, bs=256):
    """Cache base_model logits on train.npz (unflipped and horizontally flipped)."""
    model.eval()
    n = len(x)
    t_orig = np.empty(n, dtype=np.float16)
    t_flip = np.empty(n, dtype=np.float16)
    use_amp = device == "cuda"
    for s in range(0, n, bs):
        xb = torch.from_numpy(x[s:s + bs]).to(device, non_blocking=True)
        xb = xb.permute(0, 3, 1, 2).float().div_(255)
        with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
            t_orig[s:s + bs] = model(xb).float().view(-1).cpu().numpy().astype(np.float16)
            t_flip[s:s + bs] = model(xb.flip(3)).float().view(-1).cpu().numpy().astype(np.float16)
    return t_orig, t_flip


@torch.no_grad()
def accuracy(model, x, y, device, bs=256):
    # exact match to check_part_c.py: eval mode, float32, no TF32
    model.eval()
    old = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    correct = 0
    for xb, yb, _ in batches(x, y, bs, device, shuffle=False):
        f = model(xb).float().view(-1)
        correct += int((torch.where(f >= 0, 1.0, -1.0) == yb).sum())
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old
    return correct / len(y)


def prunable(model):
    """Return [(name, weight, bn_or_None, hw_area)] for every Conv2d and Linear."""
    bn_after = {}
    for m in model.modules():
        conv, bn = getattr(m, "conv", None), getattr(m, "bn", None)
        if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
            bn_after[id(conv)] = bn
    hw, hooks = {}, []
    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            def hw_hook(mod, inp, out, n=name):
                hw[n] = out.shape[2] * out.shape[3] if out.dim() == 4 else 1
            hooks.append(m.register_forward_hook(hw_hook))
    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 128, 128, device=dev))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return [(name, m.weight, bn_after.get(id(m)), hw[name])
            for name, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def magnitude(w, bn):
    # |w| scaled by |gamma| / sqrt(var + eps) of the following BatchNorm
    if bn is None:
        return w.detach().abs()
    g = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach().abs()
    return w.detach().abs() * g.view(-1, *([1] * (w.dim() - 1)))


@torch.no_grad()
def shrink(t, c):
    t.copy_(torch.sign(t) * torch.clamp(t.abs() - c, min=0))


@torch.no_grad()
def apply_masks(params, masks, opt=None):
    for n, w, bn, _ in params:
        m = masks[n]
        w.mul_(m)
        if opt is not None:
            st = opt.state.get(w)
            if st and "momentum_buffer" in st:
                st["momentum_buffer"].mul_(w != 0)
        if bn is not None:
            dead_ch = ~m.flatten(1).any(1)
            if dead_ch.any():
                bn.weight[dead_ch] = 0.0
                bn.bias[dead_ch] = torch.clamp(bn.bias[dead_ch], max=0.0)


@torch.no_grad()
def freeze_zeros(params, masks):
    for n, w, bn, _ in params:
        masks[n] &= w != 0
        if bn is not None:
            dead_bn = bn.weight == 0
            if dead_bn.any():
                w[dead_bn] = 0.0
                masks[n][dead_bn] = False
                bn.bias[dead_bn] = torch.clamp(bn.bias[dead_bn], max=0.0)


def cascade_and_fold(model, masks):
    """Exact forward zero/constant folding + backward dead-channel cascade.
    Preserves model(x) in eval mode while zeroing and freezing redundant weights."""
    model.eval()
    dev = next(model.parameters()).device
    while True:
        before = sum(int((m.weight != 0).sum()) for m in model.modules()
                     if isinstance(m, (nn.Conv2d, nn.Linear)))
        hooks, var_flags = [], {}

        def bconv_hook(mod, inp, out):
            x = inp[0]
            c_in, v_in = x[0], x[1].amax(dim=(1, 2)) > 0
            zero_in = (~v_in) & (c_in.amin(dim=(1, 2)) == 0) & (c_in.amax(dim=(1, 2)) == 0)
            const_u = (~v_in) & (~zero_in) & ((c_in.amax(dim=(1, 2)) - c_in.amin(dim=(1, 2))) == 0)
            w = mod.conv.weight.data
            if zero_in.any():
                w[:, zero_in] = 0.0
            if mod.conv.padding == (0, 0) and const_u.any():
                c_vals = c_in[const_u, 0, 0].double()
                shift = (w[:, const_u].double().sum(dim=(2, 3)) @ c_vals).to(mod.bn.running_mean.dtype)
                mod.bn.running_mean.data.sub_(shift)
                w[:, const_u] = 0.0
            # remaining weights read varying inputs, or constants that padding or an
            # earlier padded avg-pool made non-uniform: treat their outputs as varying
            has_var = (w != 0).flatten(1).any(1) & (mod.bn.weight.data != 0)
            var_flags[id(mod.conv)] = has_var
            bn = mod.bn
            c_out = torch.relu((-bn.running_mean.data.double() / torch.sqrt(bn.running_var.data.double() + bn.eps))
                               * bn.weight.data.double() + bn.bias.data.double()).float()
            y = torch.zeros_like(out)
            y[0] = c_out.view(-1, 1, 1)
            y[1, has_var] = 1.0
            y[0, has_var] = 0.0
            return y

        lin_idx = [0]

        def lin_hook(mod, inp, out):
            has_relu = lin_idx[0] < 2
            lin_idx[0] += 1
            x = inp[0]
            c_in, v_in = x[0], x[1] > 0
            zero_in = (~v_in) & (c_in == 0)
            const_in = (~v_in) & (~zero_in)
            w = mod.weight.data
            if zero_in.any():
                w[:, zero_in] = 0.0
            if const_in.any():
                mod.bias.data.add_((w[:, const_in].double() @ c_in[const_in].double()).to(mod.bias.dtype))
                w[:, const_in] = 0.0
            has_var = (w[:, v_in] != 0).any(1)
            var_flags[id(mod)] = has_var
            c_out = torch.relu(mod.bias.data) if has_relu else mod.bias.data
            y = torch.zeros_like(out)
            y[0] = c_out
            y[1, has_var] = 1.0
            y[0, has_var] = 0.0
            return y

        for mod in model.modules():
            if isinstance(mod, BasicConv2d):
                hooks.append(mod.register_forward_hook(bconv_hook))
            elif isinstance(mod, nn.Linear):
                hooks.append(mod.register_forward_hook(lin_hook))
        with torch.no_grad():
            x0 = torch.zeros((2, 3, 128, 128), dtype=torch.float32, device=dev)
            x0[1] = 1.0
            _ = model.head(model.pool(model.features(x0)).flatten(1))
        for h in hooks:
            h.remove()

        sur = type(model)().to(device=dev, dtype=torch.float64).eval()
        orig_mp = F.max_pool2d
        F.max_pool2d = lambda t, kernel_size, stride=None, padding=0, **kw: F.avg_pool2d(t, kernel_size, stride, padding)
        for name, ch in list(sur.features.named_children()):
            if isinstance(ch, nn.MaxPool2d):
                setattr(sur.features, name, nn.AvgPool2d(ch.kernel_size, ch.stride, ch.padding))
        outs, orig_to_sur = {}, {}
        with torch.no_grad():
            for (n, mo), (_, ms) in zip(model.named_modules(), sur.named_modules()):
                if isinstance(mo, BasicConv2d):
                    ms.conv.weight.copy_((mo.conv.weight != 0).double())
                    ms.bn.running_mean.zero_()
                    ms.bn.running_var.fill_(1.0 - ms.bn.eps)
                    ms.bn.bias.zero_()
                    ms.bn.weight.copy_(var_flags[id(mo.conv)].double())
                    orig_to_sur[n + ".conv"] = (mo.conv, ms.conv)
                elif isinstance(mo, nn.Linear):
                    ms.weight.copy_((mo.weight != 0).double())
                    ms.bias.zero_()
                    orig_to_sur[n] = (mo, ms)
        for i in (1, 4):
            sur.head[i] = nn.Identity()
        for key, (_, ms) in orig_to_sur.items():
            def reg_hook(k):
                def hk(mod, inp, out):
                    out.retain_grad()
                    outs[k] = out
                return hk
            ms.register_forward_hook(reg_hook(key))
        try:
            xb = torch.ones((1, 3, 128, 128), dtype=torch.float64, device=dev)
            sur.head(sur.pool(sur.features(xb)).flatten(1)).sum().backward()
        finally:
            F.max_pool2d = orig_mp

        with torch.no_grad():
            for key, (mo, _) in orig_to_sur.items():
                g = outs[key].grad
                alive = (g.abs().sum(dim=(0, 2, 3)) > 0) if g.dim() == 4 else (g.abs().sum(dim=0) > 0)
                mo.weight.data[~alive] = 0.0
            for n, mo in model.named_modules():
                if n in masks:
                    masks[n] &= mo.weight != 0
                if isinstance(mo, BasicConv2d):
                    # dead filters whose constant output is already 0; positive constants
                    # are left for the next pass to fold (training clamps them later)
                    bn = mo.bn
                    pre = bn.bias.data - bn.weight.data * bn.running_mean.data / torch.sqrt(
                        bn.running_var.data + bn.eps)
                    dead_ch = ~(mo.conv.weight != 0).flatten(1).any(1) & (pre <= 0)
                    if dead_ch.any():
                        bn.weight.data[dead_ch] = 0.0
                        bn.bias.data[dead_ch] = torch.clamp(bn.bias.data[dead_ch], max=0.0)
        after = sum(int((m.weight != 0).sum()) for m in model.modules()
                    if isinstance(m, (nn.Conv2d, nn.Linear)))
        if after == before:
            return after


@torch.no_grad()
def compact_head(head, delta=1e-2):
    """If head(pool) reads one pooled channel x >= 0 and sign(f) changes exactly once in x,
    rewrite head in place as the same decision rule with 3 weights. Returns True if done."""
    l0, l3, l5 = head[0], head[3], head[5]
    cols = torch.nonzero((l0.weight != 0).any(0)).flatten()
    if len(cols) != 1 or int((l0.weight != 0).sum() + (l3.weight != 0).sum()
                             + (l5.weight != 0).sum()) <= 3:
        return False
    col = int(cols[0])
    a, b0 = l0.weight[:, col].double().cpu(), l0.bias.double().cpu()
    w3, b3 = l3.weight.double().cpu(), l3.bias.double().cpu()
    w5, b5 = l5.weight.double().cpu()[0], l5.bias.double().cpu()[0]

    def f(x):
        u = torch.relu(a[None] * x[:, None] + b0[None])
        return torch.relu(u @ w3.T + b3[None]) @ w5 + b5

    def hidden1(x):
        return torch.relu(a[None] * x[:, None] + b0[None])

    # f is piecewise linear in x: kinks where head.0 or head.3 pre-activations cross 0
    pts = {0.0}
    nz = a != 0
    pts.update(float(v) for v in (-b0[nz] / a[nz]) if v > 0)
    p1 = sorted(pts)
    for i, lo in enumerate(p1):
        last = i == len(p1) - 1
        hi = lo + 1.0 if last else p1[i + 1]
        h_lo, h_hi = hidden1(torch.tensor([lo, hi], dtype=torch.float64))
        z_lo, z_hi = h_lo @ w3.T + b3, h_hi @ w3.T + b3
        ok = z_lo != z_hi
        r = lo + (hi - lo) * z_lo[ok] / (z_lo[ok] - z_hi[ok])
        r = r[(r > lo) & ((r < hi) | last)]
        pts.update(float(v) for v in r)
    p = sorted(pts)
    # f is affine beyond the last kink: add a point past its root, if any
    f_end = f(torch.tensor([p[-1], p[-1] + 1.0], dtype=torch.float64))
    far = p[-1] + 1.0
    if f_end[1] != f_end[0]:
        far = max(far, p[-1] - float(f_end[0] / (f_end[1] - f_end[0])) + 1.0)
    p = torch.tensor(p + [far], dtype=torch.float64)
    fp = f(p)
    if (fp == 0).any():
        return False
    pos = fp >= 0
    flips = torch.nonzero(pos[1:] != pos[:-1]).flatten()
    if len(flips) != 1:
        return False
    j = int(flips[0])
    x0, x1, f0, f1 = float(p[j]), float(p[j + 1]), float(fp[j]), float(fp[j + 1])
    t = x0 + (x1 - x0) * f0 / (f0 - f1)
    left_pos = bool(pos[0])
    for layer in (l0, l3, l5):
        layer.weight.zero_()
        layer.bias.zero_()
    # +1 on x <= t: f = relu(t + delta - x) - delta;  +1 on x >= t: f = relu(x - t + delta) - delta
    l0.weight[0, col] = -1.0 if left_pos else 1.0
    l0.bias[0] = (t + delta) if left_pos else (delta - t)
    l3.weight[0, 0] = 1.0
    l5.weight[0, 0] = 1.0
    l5.bias[0] = -delta
    return True


@torch.no_grad()
def snap_to_k(params, masks, target_k, block_min):
    """Zero and freeze the globally smallest |w|_eff so at most target_k weights
    remain non-zero, while keeping up to block_min weights in every block."""
    cur_k = sum(int((w != 0).sum()) for _, w, _, _ in params)
    if cur_k <= target_k:
        return
    mags = {}
    blocks = {}
    for n, w, bn, _ in params:
        m = torch.where(masks[n] & (w != 0), magnitude(w, bn).float(), torch.zeros_like(w, dtype=torch.float32))
        mags[n] = m
        blk = ".".join(n.split(".")[:2])
        blocks.setdefault(blk, []).append(n)

    protected = {n: torch.zeros_like(masks[n], dtype=torch.bool) for n, _, _, _ in params}
    prot_count = 0
    for blk, names in blocks.items():
        flat = torch.cat([mags[n].flatten() for n in names])
        pos = int((flat > 0).sum())
        keep_b = min(block_min, pos)
        if keep_b > 0:
            thr_b = torch.topk(flat, keep_b).values[-1].item()
            rem = keep_b
            for n in names:
                sel = (mags[n] >= thr_b) & (mags[n] > 0)
                if int(sel.sum()) > rem:
                    idx = torch.nonzero(sel.flatten(), as_tuple=False).squeeze(1)[:rem]
                    sel = torch.zeros_like(sel.flatten())
                    sel[idx] = True
                    sel = sel.view_as(mags[n])
                protected[n] = sel
                rem -= int(sel.sum())
                prot_count += int(sel.sum())

    extra = max(0, target_k - prot_count)
    rem_scores = torch.cat([mags[n][(~protected[n]) & (mags[n] > 0)].flatten() for n, _, _, _ in params])
    if extra == 0 or rem_scores.numel() == 0:
        keep_extra = {n: torch.zeros_like(masks[n], dtype=torch.bool) for n, _, _, _ in params}
    elif extra >= rem_scores.numel():
        keep_extra = {n: (~protected[n]) & (mags[n] > 0) for n, _, _, _ in params}
    else:
        thr = torch.topk(rem_scores.cpu(), extra).values[-1].item()
        left = extra
        keep_extra = {}
        for n, _, _, _ in params:
            cand = (~protected[n]) & (mags[n] > thr)
            keep_extra[n] = cand
            left -= int(cand.sum())
        if left > 0:
            for n, _, _, _ in params:
                ties = (~protected[n]) & (~keep_extra[n]) & (mags[n] == thr)
                if ties.any() and left > 0:
                    idx = torch.nonzero(ties.flatten(), as_tuple=False).squeeze(1)[:left]
                    add = torch.zeros_like(ties.flatten())
                    add[idx] = True
                    keep_extra[n] = keep_extra[n] | add.view_as(ties)
                    left -= len(idx)

    for n, w, bn, _ in params:
        keep = protected[n] | keep_extra[n]
        masks[n] &= keep
        w.mul_(masks[n])
        if bn is not None:
            dead_ch = ~masks[n].flatten(1).any(1)
            if dead_ch.any():
                bn.weight[dead_ch] = 0.0
                bn.bias[dead_ch] = torch.clamp(bn.bias[dead_ch], max=0.0)


@torch.no_grad()
def prune_to(params, masks, sparsity, floor):
    # legacy cubic magnitude pruning for stages > 0
    total = sum(w.numel() for _, w, _, _ in params)
    k = int(total * sparsity)
    if k <= 0:
        return
    mags = [torch.where(masks[n].bool(), magnitude(w, bn), torch.zeros_like(w))
            for n, w, bn, _ in params]
    flat = torch.cat([m.flatten().float() for m in mags])
    thresh = torch.kthvalue(flat.cpu(), k).values.item()
    for (n, w, _, _), m in zip(params, mags):
        keep = m > thresh
        least = math.ceil(floor * (1 - sparsity) * w.numel())
        if int(keep.sum()) < least:
            keep = m >= torch.topk(m.flatten(), least).values[-1]
        masks[n] &= keep
        w.mul_(masks[n])


@torch.no_grad()
def recalibrate_bn(model, params, masks, data, cfg, device, rng):
    """Refresh BatchNorm running mean/var on training batches with exact sparse weights."""
    n_batches = cfg.get("bn_recal_batches", 0)
    if n_batches <= 0:
        return
    x, y = data
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    saved_mom = [b.momentum for b in bns]
    for b in bns:
        b.reset_running_stats()
        b.momentum = None  # cumulative moving average
    model.train()
    seen = 0
    for xb, _, _ in batches(x, y, cfg["batch_size"], device, True, rng, flip=True):
        _ = model(xb)
        seen += 1
        if seen >= n_batches:
            break
    for b, mom in zip(bns, saved_mom):
        b.momentum = mom
    apply_masks(params, masks)
    model.eval()


def count_nonzero(params):
    return int(sum(int((w != 0).sum()) for _, w, _, _ in params))


def distill_loss(f, f_teacher, yb, kd_w, temp):
    hinge = F.relu(1 - yb * f).mean()
    if kd_w <= 0 or f_teacher is None:
        return hinge
    ft = f_teacher.float()
    # Soft binary KL + logit Huber alignment so both probabilities and margins match
    p_t = torch.sigmoid(ft / temp)
    kl = F.binary_cross_entropy_with_logits(f / temp, p_t, reduction="mean") * (temp * temp)
    reg = F.smooth_l1_loss(f, ft.clamp(-6.0, 6.0))
    return (1.0 - kd_w) * hinge + kd_w * (0.5 * kl + 0.5 * reg)


def train_epoch(model, head, params, masks, opt, sched, scaler, data, cfg, device, rng,
                deadline, shrink_on=True, teacher=None):
    x, y = data
    model.train()
    res_p = cfg.get("res_power", 0.0)
    lam_bn = cfg.get("lam_bn", 0.0) if shrink_on else 0.0
    kd_w = 0.0 if shrink_on else cfg.get("kd_weight", 0.0)
    kd_t = cfg.get("kd_temp", 2.0)

    layer_lam = []
    for n, w, bn, hw in params:
        if not shrink_on:
            lam = cfg["lam_head"] if w is head.weight else 0.0
        elif w is head.weight:
            lam = cfg["lam_head"]
        else:
            scale = (max(1.0, hw / 169.0) ** res_p) if (w.dim() == 4 and res_p > 0) else 1.0
            lam = cfg["lam_hidden"] * scale
        layer_lam.append((n, w, bn, lam))

    for xb, yb, tb in batches(x, y, cfg["batch_size"], device, True, rng, flip=True,
                              fraction=cfg["train_fraction"], teacher=teacher):
        if time.time() > deadline:
            return False
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            f = model(xb).float().view(-1)
        loss = distill_loss(f, tb, yb, kd_w, kd_t)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        lr = opt.param_groups[0]["lr"]
        sched.step()
        for _, w, bn, lam in layer_lam:
            if lam > 0:
                shrink(w, lr * lam)
            if lam_bn > 0 and bn is not None:
                shrink(bn.weight, lr * lam_bn)
        apply_masks(params, masks, opt=opt)

    freeze_zeros(params, masks)
    if shrink_on:
        cascade_and_fold(model, masks)
    return True


def save(model, path):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def main(input_path, out_dir, cfg):
    os.makedirs(out_dir, exist_ok=True)
    deadline = START + cfg["budget_hours"] * 3600
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    sys.path.insert(0, input_path)
    from model import GenderInception

    model = GenderInception()
    model.load_state_dict(torch.load(os.path.join(input_path, "base_model.pt"), map_location="cpu"))
    model = model.to(device)
    head = model.head[-1]
    params = prunable(model)
    hidden = [p for p in params if p[1] is not head.weight]
    masks = {n: (w != 0) for n, w, _, _ in params}
    total = sum(w.numel() for _, w, _, _ in params)

    train = load_npz(os.path.join(input_path, "train.npz"))
    xv, yv = load_npz(os.path.join(input_path, "public_test.npz"))
    teacher = None
    if cfg.get("snap_targets") and cfg.get("kd_weight", 0.0) > 0:
        teacher = precompute_teacher(model, train[0], device)
        print(f"teacher      cached {len(train[1]):,} pairs  {(time.time() - START) / 3600:.2f} h",
              flush=True)

    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    steps_per_epoch = max(1, math.ceil(len(train[1]) * cfg["train_fraction"] / cfg["batch_size"]))

    history = []
    best = {"K": None}
    best_state = None
    out_file = os.path.join(out_dir, "sparse_model.pt")

    def checkpoint(label, sparsity):
        nonlocal best_state
        # score and save the 3-weight head if it is the same rule; train on with the original
        head_state = {k: v.clone() for k, v in model.head.state_dict().items()}
        compact = cfg.get("compact_head", True) and compact_head(model.head)
        acc = accuracy(model, xv, yv, device)
        K = count_nonzero(params)
        hours = (time.time() - START) / 3600
        history.append({"stage": label, "target_sparsity": sparsity, "public_acc": acc, "K": K,
                        "hours": hours, "compact_head": bool(compact)})
        print(f"{label:12s} acc {acc:.4f}  K {K:>10,}  {hours:.2f} h{'  (3-weight head)' if compact else ''}",
              flush=True)
        is_best = acc >= cfg["target_acc"] and (best["K"] is None or (K, -acc) < (best["K"], -best["acc"]))
        if is_best:
            best.update(K=K, acc=acc, stage=label)
            save(model, out_file)
        if compact:
            model.head.load_state_dict(head_state)
        if is_best:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        with open(os.path.join(out_dir, "progress.json"), "w") as f:
            json.dump({"cfg": cfg, "total_weights": total, "best": best, "history": history}, f,
                      indent=1)

    def run_epochs(label, n, lr, lr_min, sparsity, shrink_on=True, use_teacher=False):
        if n <= 0:
            return True
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg["momentum"], nesterov=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, n * steps_per_epoch), eta_min=lr_min)
        for e in range(1, n + 1):
            if not train_epoch(model, head, params, masks, opt, sched, scaler, train, cfg, device,
                               rng, deadline, shrink_on=shrink_on,
                               teacher=teacher if use_teacher else None):
                return False
            checkpoint(f"{label}.{e}", sparsity)
        return True

    checkpoint("dense", 0.0)
    if not run_epochs("hinge", cfg["hinge_epochs"], cfg["lr"], cfg.get("lr_min", 0.0), 0.0,
                      shrink_on=True, use_teacher=False):
        return

    # Stage 2: progressive dust-snapping + exact cascade/fold + unpenalized KD fine-tuning
    for idx, target_k in enumerate(cfg.get("snap_targets") or (), 1):
        if count_nonzero(params) <= target_k:
            continue
        if (best_state is not None and best.get("stage") != "dense"
                and history[-1]["public_acc"] < cfg["target_acc"] - 0.005):
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            for n, w, _, _ in params:
                masks[n].copy_(w != 0)
        snap_to_k(hidden, masks, max(1, target_k - int((head.weight != 0).sum())), cfg["block_min"])
        cascade_and_fold(model, masks)
        if not run_epochs(f"snap{idx}", cfg["snap_epochs"], cfg["snap_lr"], 0.0,
                          1.0 - count_nonzero(params) / total, shrink_on=False, use_teacher=True):
            return
        pre_bn_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        pre_bn_acc = history[-1]["public_acc"]
        recalibrate_bn(model, params, masks, train, cfg, device, rng)
        cascade_and_fold(model, masks)
        checkpoint(f"snap{idx}.bn", 1.0 - count_nonzero(params) / total)
        acc_now = max(pre_bn_acc, history[-1]["public_acc"])
        if history[-1]["public_acc"] < pre_bn_acc:
            model.load_state_dict({k: v.to(device) for k, v in pre_bn_state.items()})
            for n, w, _, _ in params:
                masks[n].copy_(w != 0)
        if acc_now < cfg["target_acc"] and cfg.get("rescue_epochs", 0) > 0:
            if not run_epochs(f"snap{idx}r", cfg["rescue_epochs"], cfg["snap_lr"] / 2, 0.0,
                              1.0 - count_nonzero(params) / total, shrink_on=False, use_teacher=True):
                return
            acc_now = history[-1]["public_acc"]
        if acc_now < cfg["target_acc"] - 0.025:
            break

    # Legacy gradual magnitude pruning mode (used only when stages > 0)
    for t in range(1, cfg["stages"] + 1):
        sparsity = cfg["final_sparsity"] * (1 - (1 - t / cfg["stages"]) ** 3)
        prune_to(hidden, masks, sparsity, cfg["layer_floor"])
        if not run_epochs(f"stage{t}", cfg["epochs_per_stage"], cfg["lr"], 0.0, sparsity,
                          shrink_on=True, use_teacher=False):
            break
        if history[-1]["public_acc"] < cfg["target_acc"] - 0.02:
            break
    run_epochs("finetune", cfg["finetune_epochs"], cfg["lr"] / 3, 0.0,
               history[-1]["target_sparsity"], shrink_on=False, use_teacher=False)


if __name__ == "__main__":
    cfg = dict(CFG, **json.loads(sys.argv[3])) if len(sys.argv) > 3 else CFG
    main(sys.argv[1], sys.argv[2], cfg)
