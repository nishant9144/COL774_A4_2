"""COL774 A4.2 part (c): sparse GenderInception (InceptionV3) on CelebA.

    python training.py input_path output_path

input_path holds train.npz, public_test.npz, model.py and base_model.pt (the
Kaggle dataset directory). Writes output_path/sparse_model.pt, the state dict
of a GenderInception whose pruned conv / linear weights are exact zeros, and
progress.json with the search history (for the report).

Method (starting from base_model.pt):
  * loss: hinge loss on the SVM head f = head[-1], labels in {-1, +1}, plus the
    1-norm margin constraint on the head applied as a proximal shrink after
    every optimiser step (Section B.5 / B.7 of the statement);
  * sparsification: gradual magnitude pruning. The fraction of zero weights
    follows a cubic schedule towards `final_sparsity`; at every pruning step
    the smallest weights (by effective magnitude, |w| scaled by the following
    batch-norm gain for convolutions) over all conv and linear layers are set
    to zero and frozen with a binary mask. Masks are re-applied after every
    optimiser step, so momentum cannot revive a frozen weight;
  * after every pruning stage the model is fine-tuned briefly and evaluated on
    public_test.npz. The sparsest model whose public accuracy is at least
    `target_acc` (a safety margin above the 0.97 gate) is written to disk.
A wall-clock guard stops well inside the 12 h Kaggle session.
"""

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
    "lr": 0.01,                 # SGD + Nesterov momentum, cosine within each stage
    "momentum": 0.9,
    "lam_head": 1e-4,           # 1-norm margin constraint on the SVM head
    "dense_epochs": 1,          # hinge-loss adaptation of the head before pruning
    "stages": 24,               # pruning stages
    "epochs_per_stage": 1,
    "final_sparsity": 0.997,    # fraction of zero weights at the last stage
    "finetune_epochs": 2,       # after the last stage
    "target_acc": 0.975,        # public accuracy required to keep a model
    "train_fraction": 1.0,      # fraction of train.npz used per epoch
    "budget_hours": 11.0,
    "seed": 0,
}


# ----------------------------------------------------------------------------
# data

def load_npz(path):
    with np.load(path) as f:
        return f["x"], f["y"].astype(np.float32)


def batches(x, y, bs, device, shuffle, rng=None, flip=False, fraction=1.0):
    """uint8 NHWC numpy -> float NCHW in [0, 1] on the GPU, one batch at a time."""
    n = len(y)
    idx = rng.permutation(n)[: int(n * fraction)] if shuffle else np.arange(n)
    for s in range(0, len(idx), bs):
        j = np.sort(idx[s:s + bs]) if shuffle else idx[s:s + bs]
        xb = torch.from_numpy(x[j]).to(device, non_blocking=True)
        xb = xb.permute(0, 3, 1, 2).float().div_(255)
        if flip:
            m = torch.rand(len(j), device=device) < 0.5
            xb[m] = xb[m].flip(3)
        yield xb, torch.from_numpy(y[j]).to(device)


@torch.no_grad()
def accuracy(model, x, y, device, bs=256):
    """Public accuracy exactly as check_part_c.py computes it: eval mode,
    float32, no TF32."""
    model.eval()
    tf32 = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    correct = 0
    for xb, yb in batches(x, y, bs, device, shuffle=False):
        f = model(xb).float().view(-1)
        correct += int((torch.where(f >= 0, 1.0, -1.0) == yb).sum())
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf32
    return correct / len(y)


# ----------------------------------------------------------------------------
# sparsity

def prunable(model):
    """(name, weight, gain) for every conv and linear weight. `gain` is the
    per-output-channel factor gamma / sqrt(var + eps) of the batch norm that
    follows a convolution (None for linear layers or a conv without one)."""
    out = []
    bn_after = {}
    for _, m in model.named_modules():
        conv, bn = getattr(m, "conv", None), getattr(m, "bn", None)
        if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
            bn_after[id(conv)] = bn
    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            out.append((name, m.weight, bn_after.get(id(m))))
    return out


def effective_magnitude(w, bn):
    if bn is None:
        return w.detach().abs()
    g = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach().abs()
    return w.detach().abs() * g.view(-1, *([1] * (w.dim() - 1)))


@torch.no_grad()
def prune_to(params, masks, sparsity):
    """Zero (and freeze) the globally smallest weights until `sparsity` of all
    prunable weights are zero. Already-frozen weights stay frozen."""
    total = sum(w.numel() for _, w, _ in params)
    k = int(total * sparsity)  # params excludes the head, so this is its share
    if k <= 0:
        return
    scores = [torch.where(masks[n].bool(), effective_magnitude(w, bn), torch.zeros_like(w))
              for n, w, bn in params]
    flat = torch.cat([s.flatten().float() for s in scores])
    thresh = torch.kthvalue(flat.cpu(), k).values.item()
    for (n, w, _), s in zip(params, scores):
        masks[n] &= s > thresh
        w.mul_(masks[n])


@torch.no_grad()
def freeze_zeros(params, masks):
    """Weights that are exactly zero (e.g. shrunk head weights) stay zero."""
    for n, w, _ in params:
        masks[n] &= w != 0


@torch.no_grad()
def apply_masks(params, masks):
    for n, w, _ in params:
        w.mul_(masks[n])


@torch.no_grad()
def shrink_head(head, c):
    w = head.weight
    w.copy_(torch.sign(w) * torch.clamp(w.abs() - c, min=0))


def count_nonzero(params):
    return int(sum(int((w != 0).sum()) for _, w, _ in params))


# ----------------------------------------------------------------------------
# training

def train_epoch(model, head, params, masks, opt, sched, data, cfg, device, rng, deadline):
    x, y = data
    model.train()
    scaler = train_epoch.scaler
    for xb, yb in batches(x, y, cfg["batch_size"], device, True, rng, flip=True,
                          fraction=cfg["train_fraction"]):
        if time.time() > deadline:
            return False
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            f = model(xb).float().view(-1)
        loss = F.relu(1 - yb * f).mean()  # hinge loss: only support vectors push
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        shrink_head(head, opt.param_groups[0]["lr"] * cfg["lam_head"])
        apply_masks(params, masks)
    return True


train_epoch.scaler = None


def main(argv, cfg=CFG):
    input_path, out_dir = argv[1], argv[2]
    os.makedirs(out_dir, exist_ok=True)
    deadline = START + cfg["budget_hours"] * 3600
    device = "cuda" if torch.cuda.is_available() else "cpu"  # cpu only for smoke tests
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    sys.path.insert(0, input_path)
    from model import GenderInception  # noqa: E402

    model = GenderInception()
    model.load_state_dict(torch.load(os.path.join(input_path, "base_model.pt"), map_location="cpu"))
    model = model.to(device)
    head = model.head[-1]
    params = prunable(model)
    # the SVM head (512 weights) is sparsified by its 1-norm shrink only, so the
    # global magnitude ranking can never delete the output unit
    to_prune = [p for p in params if p[1] is not head.weight]
    masks = {n: (w != 0) for n, w, _ in params}
    total = sum(w.numel() for _, w, _ in params)

    train = load_npz(os.path.join(input_path, "train.npz"))
    xv, yv = load_npz(os.path.join(input_path, "public_test.npz"))
    train_epoch.scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    steps_per_epoch = math.ceil(len(train[1]) * cfg["train_fraction"] / cfg["batch_size"])

    history = []
    best = {"K": None}
    out_file = os.path.join(out_dir, "sparse_model.pt")

    def checkpoint(stage, sparsity):
        acc = accuracy(model, xv, yv, device)
        K = count_nonzero(params)
        history.append({"stage": stage, "target_sparsity": sparsity, "public_acc": acc, "K": K,
                        "hours": (time.time() - START) / 3600})
        if acc >= cfg["target_acc"] and (best["K"] is None or K < best["K"]):
            best.update(K=K, acc=acc, stage=stage)
            torch.save(model.state_dict(), out_file)
        with open(os.path.join(out_dir, "progress.json"), "w") as f:
            json.dump({"cfg": cfg, "total_weights": total, "best": best, "history": history}, f,
                      indent=1)

    def run_epochs(n, lr):
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg["momentum"], nesterov=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n * steps_per_epoch)
        for _ in range(n):
            if not train_epoch(model, head, params, masks, opt, sched, train, cfg, device, rng,
                               deadline):
                return False
        return True

    checkpoint("dense", 0.0)  # base_model.pt passes the gate, so a valid file exists early
    if not run_epochs(cfg["dense_epochs"], cfg["lr"]):
        return
    checkpoint("dense-hinge", 0.0)

    s_f = cfg["final_sparsity"]
    for t in range(1, cfg["stages"] + 1):
        sparsity = s_f * (1 - (1 - t / cfg["stages"]) ** 3)  # cubic schedule
        freeze_zeros(params, masks)
        prune_to(to_prune, masks, sparsity)
        if not run_epochs(cfg["epochs_per_stage"], cfg["lr"]):
            break
        checkpoint(f"stage{t}", sparsity)
        if history[-1]["public_acc"] < cfg["target_acc"] - 0.02:
            break  # pruned too far for fine-tuning to recover; stop going sparser
    run_epochs(cfg["finetune_epochs"], cfg["lr"] / 3)
    checkpoint("finetune", history[-1]["target_sparsity"])


if __name__ == "__main__":
    main(sys.argv)
