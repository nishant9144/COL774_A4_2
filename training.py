# COL774 A4.2 part (c): make GenderInception (InceptionV3) sparse on CelebA.
#
# usage: python training.py input_path output_path ['{"key": value, ...}']
#
# input_path is the Kaggle dataset directory (train.npz, public_test.npz,
# model.py, base_model.pt). Writes sparse_model.pt and progress.json (history
# for the report) to output_path. The optional JSON argument overrides CFG.
#
# Method (the SVM-head method of the statement), starting from base_model.pt:
#  - hinge loss on the output unit head[-1] (the SVM head);
#  - after every optimiser step, the 1-norm shrink (soft-thresholding) of every
#    conv and linear weight: lam_head on the head, lam_hidden on the rest;
#  - weights that are exactly 0 at the end of an epoch are frozen with masks,
#    and the masks are applied after every step so momentum cannot revive them;
#  - after every epoch the model is scored on public_test.npz and the sparsest
#    model with accuracy >= target_acc is saved.
# With stages > 0 the script instead does gradual magnitude pruning (cubic
# schedule up to final_sparsity, fine-tuning after every stage). That lost to
# the shrink in our search and is kept only to reproduce those runs.

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

START = time.time()

CFG = {
    "batch_size": 128,
    "lr": 0.01,               # SGD with Nesterov momentum, cosine decay
    "momentum": 0.9,
    "lam_head": 1e-4,         # 1-norm shrink of the SVM head
    "lam_hidden": 5e-3,       # 1-norm shrink of all other weights
    "hinge_epochs": 10,       # epochs of hinge loss + shrink
    # magnitude pruning, only used when stages > 0
    "stages": 0,
    "epochs_per_stage": 5,
    "final_sparsity": 0.997,
    "layer_floor": 0.2,       # no layer below 1/5 of the average density
    "finetune_epochs": 0,
    "target_acc": 0.975,      # keep a margin above the 0.97 gate
    "train_fraction": 1.0,
    "budget_hours": 11.0,     # Kaggle sessions end at 12 h
    "seed": 0,
}


def load_npz(path):
    with np.load(path) as f:
        return f["x"], f["y"].astype(np.float32)


def batches(x, y, bs, device, shuffle, rng=None, flip=False, fraction=1.0):
    # uint8 NHWC images -> float NCHW in [0, 1]
    n = len(y)
    idx = rng.permutation(n)[:int(n * fraction)] if shuffle else np.arange(n)
    for s in range(0, len(idx), bs):
        j = np.sort(idx[s:s + bs]) if shuffle else idx[s:s + bs]
        xb = torch.from_numpy(x[j]).to(device, non_blocking=True)
        xb = xb.permute(0, 3, 1, 2).float().div_(255)
        if flip:  # random horizontal flips
            m = torch.rand(len(j), device=device) < 0.5
            xb[m] = xb[m].flip(3)
        yield xb, torch.from_numpy(y[j]).to(device)


@torch.no_grad()
def accuracy(model, x, y, device, bs=256):
    # same as check_part_c.py: eval mode, float32, no TF32
    model.eval()
    old = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    correct = 0
    for xb, yb in batches(x, y, bs, device, shuffle=False):
        f = model(xb).float().view(-1)
        correct += int((torch.where(f >= 0, 1.0, -1.0) == yb).sum())
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old
    return correct / len(y)


def prunable(model):
    # (name, weight, batch norm after it or None) for every conv and linear layer
    bn_after = {}
    for m in model.modules():
        conv, bn = getattr(m, "conv", None), getattr(m, "bn", None)
        if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
            bn_after[id(conv)] = bn
    return [(name, m.weight, bn_after.get(id(m))) for name, m in model.named_modules()
            if isinstance(m, (nn.Conv2d, nn.Linear))]


def magnitude(w, bn):
    # |w|, scaled by gamma / sqrt(var + eps) of the batch norm after a conv,
    # so that weights of different layers can be compared
    if bn is None:
        return w.detach().abs()
    g = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach().abs()
    return w.detach().abs() * g.view(-1, *([1] * (w.dim() - 1)))


@torch.no_grad()
def prune_to(params, masks, sparsity, floor):
    """Zero and freeze the globally smallest weights until `sparsity` of them
    are zero. Every layer keeps at least floor * (1 - sparsity) of its weights,
    otherwise small layers (like the head) can be emptied completely, which
    cuts the network."""
    total = sum(w.numel() for _, w, _ in params)
    k = int(total * sparsity)
    if k <= 0:
        return
    mags = [torch.where(masks[n].bool(), magnitude(w, bn), torch.zeros_like(w))
            for n, w, bn in params]
    flat = torch.cat([m.flatten().float() for m in mags])
    thresh = torch.kthvalue(flat.cpu(), k).values.item()
    for (n, w, _), m in zip(params, mags):
        keep = m > thresh
        least = math.ceil(floor * (1 - sparsity) * w.numel())
        if int(keep.sum()) < least:
            keep = m >= torch.topk(m.flatten(), least).values[-1]
        masks[n] &= keep
        w.mul_(masks[n])


@torch.no_grad()
def apply_masks(params, masks):
    for n, w, _ in params:
        w.mul_(masks[n])


@torch.no_grad()
def freeze_zeros(params, masks):
    for n, w, _ in params:
        masks[n] &= w != 0


@torch.no_grad()
def shrink(w, c):
    w.copy_(torch.sign(w) * torch.clamp(w.abs() - c, min=0))


def count_nonzero(params):
    return int(sum(int((w != 0).sum()) for _, w, _ in params))


def train_epoch(model, head, params, masks, opt, sched, scaler, data, cfg, device, rng, deadline):
    """One epoch with the hinge loss. After every step: shrink, then masks.
    Returns False when the time is up."""
    x, y = data
    model.train()
    for xb, yb in batches(x, y, cfg["batch_size"], device, True, rng, flip=True,
                          fraction=cfg["train_fraction"]):
        if time.time() > deadline:
            return False
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            f = model(xb).float().view(-1)
        loss = F.relu(1 - yb * f).mean()  # hinge loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        lr = opt.param_groups[0]["lr"]
        sched.step()
        for _, w, _ in params:
            lam = cfg["lam_head"] if w is head.weight else cfg["lam_hidden"]
            if lam > 0:
                shrink(w, lr * lam)
        apply_masks(params, masks)
    freeze_zeros(params, masks)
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
    # the head is only shrunk, never magnitude-pruned, so the output unit always survives
    hidden = [p for p in params if p[1] is not head.weight]
    masks = {n: (w != 0) for n, w, _ in params}
    total = sum(w.numel() for _, w, _ in params)

    train = load_npz(os.path.join(input_path, "train.npz"))
    xv, yv = load_npz(os.path.join(input_path, "public_test.npz"))
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    steps_per_epoch = math.ceil(len(train[1]) * cfg["train_fraction"] / cfg["batch_size"])

    history = []
    best = {"K": None}
    out_file = os.path.join(out_dir, "sparse_model.pt")

    def checkpoint(label, sparsity):
        acc = accuracy(model, xv, yv, device)
        K = count_nonzero(params)
        hours = (time.time() - START) / 3600
        history.append({"stage": label, "target_sparsity": sparsity, "public_acc": acc, "K": K,
                        "hours": hours})
        print(f"{label:12s} acc {acc:.4f}  K {K:>10,}  {hours:.2f} h", flush=True)
        if acc >= cfg["target_acc"] and (best["K"] is None or (K, -acc) < (best["K"], -best["acc"])):
            best.update(K=K, acc=acc, stage=label)
            save(model, out_file)
        with open(os.path.join(out_dir, "progress.json"), "w") as f:
            json.dump({"cfg": cfg, "total_weights": total, "best": best, "history": history}, f,
                      indent=1)

    def run_epochs(label, n, lr, sparsity):
        # n epochs with a fresh optimizer and one cosine schedule
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg["momentum"], nesterov=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n * steps_per_epoch))
        for e in range(1, n + 1):
            if not train_epoch(model, head, params, masks, opt, sched, scaler, train, cfg, device,
                               rng, deadline):
                return False
            checkpoint(f"{label}.{e}", sparsity)
        return True

    checkpoint("dense", 0.0)  # the base model passes the gate, so there is always a file
    if not run_epochs("hinge", cfg["hinge_epochs"], cfg["lr"], 0.0):
        return

    for t in range(1, cfg["stages"] + 1):
        sparsity = cfg["final_sparsity"] * (1 - (1 - t / cfg["stages"]) ** 3)
        prune_to(hidden, masks, sparsity, cfg["layer_floor"])
        if not run_epochs(f"stage{t}", cfg["epochs_per_stage"], cfg["lr"], sparsity):
            break
        if history[-1]["public_acc"] < cfg["target_acc"] - 0.02:
            break  # pruned too far, stop here and fine-tune
    run_epochs("finetune", cfg["finetune_epochs"], cfg["lr"] / 3, history[-1]["target_sparsity"])


if __name__ == "__main__":
    cfg = dict(CFG, **json.loads(sys.argv[3])) if len(sys.argv) > 3 else CFG
    main(sys.argv[1], sys.argv[2], cfg)
