"""COL774 A4.2 part (c): sparse GenderInception (InceptionV3) on CelebA.

    python training.py input_path output_path ['{"cfg_key": value, ...}']

input_path holds train.npz, public_test.npz, model.py and base_model.pt (the
Kaggle dataset directory). Writes output_path/sparse_model.pt, the state dict
of a GenderInception whose pruned conv / linear weights are exact zeros, and
progress.json with the search history (for the report). The optional third
argument overrides entries of CFG (used only for comparison runs).

Method (starting from base_model.pt):
  * loss: hinge loss on the SVM head f = head[-1], labels in {-1, +1}, plus the
    1-norm margin constraint on the head applied as a proximal shrink after
    every optimiser step (Section B.5 / B.7 of the statement);
  * sparsification: gradual magnitude pruning. The fraction of zero weights
    follows a cubic schedule towards `final_sparsity`; at every pruning stage
    the smallest weights (by effective magnitude, |w| scaled by the following
    batch-norm gain for convolutions) over all conv and linear layers are set
    to zero and frozen with a binary mask. Masks are re-applied after every
    optimiser step, so momentum cannot revive a frozen weight, and weights
    that are exactly zero at the end of an epoch are frozen (Section B.6);
  * every pruning stage is followed by fine-tuning, and the model is evaluated
    on public_test.npz after every epoch. The sparsest model whose public
    accuracy is at least `target_acc` (a safety margin above the 0.97 gate) is
    written to disk.
With lam_hidden > 0 and stages = 0 the script instead runs the plain method of
Section B.7 (shrink of every weight, freezing), for comparison in the report.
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
    "lam_hidden": 0.0,          # 1-norm shrink of all other weights (0 = off)
    "hinge_epochs": 1,          # hinge-loss adaptation of the head before pruning
    "stages": 24,               # pruning stages
    "epochs_per_stage": 2,
    "final_sparsity": 0.997,    # fraction of zero weights at the last stage
    "layer_floor": 0.2,         # no layer sparser than 1/5 of the average density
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
def prune_to(params, masks, sparsity, floor):
    """Zero (and freeze) the globally smallest weights until `sparsity` of all
    prunable weights are zero. Already-frozen weights stay frozen. No layer
    keeps fewer than `floor` times the average density (1 - sparsity) of its
    weights: the global ranking could otherwise empty a whole layer (e.g. a
    head layer, whose weights are small) and cut every path to the output."""
    total = sum(w.numel() for _, w, _ in params)
    k = int(total * sparsity)  # params excludes the head, so this is its share
    if k <= 0:
        return
    scores = [torch.where(masks[n].bool(), effective_magnitude(w, bn), torch.zeros_like(w))
              for n, w, bn in params]
    flat = torch.cat([s.flatten().float() for s in scores])
    thresh = torch.kthvalue(flat.cpu(), k).values.item()
    for (n, w, _), s in zip(params, scores):
        keep = s > thresh
        least = math.ceil(floor * (1 - sparsity) * w.numel())
        if int(keep.sum()) < least:  # keep this layer's `least` largest weights instead
            keep = s >= torch.topk(s.flatten(), least).values[-1]
        masks[n] &= keep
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
def shrink(w, c):
    """Soft-thresholding S_c of Eq. (13): every entry moves c towards zero."""
    w.copy_(torch.sign(w) * torch.clamp(w.abs() - c, min=0))


def count_nonzero(params):
    return int(sum(int((w != 0).sum()) for _, w, _ in params))


# ----------------------------------------------------------------------------
# training

def train_epoch(model, head, params, masks, opt, sched, scaler, data, cfg, device, rng,
                deadline):
    """One pass of hinge-loss training. After every optimiser step: the 1-norm
    shrink, then the masks. At the end of the epoch new zeros are frozen.
    Returns False if the deadline was hit."""
    x, y = data
    model.train()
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
        lr = opt.param_groups[0]["lr"]  # the step size just used
        sched.step()
        for _, w, _ in params:
            lam = cfg["lam_head"] if w is head.weight else cfg["lam_hidden"]
            if lam > 0:
                shrink(w, lr * lam)
        apply_masks(params, masks)
    freeze_zeros(params, masks)
    return True


def save(model, path):
    """Atomic write, so an interrupted save never leaves a broken file."""
    torch.save(model.state_dict(), path + ".tmp")
    os.replace(path + ".tmp", path)


def main(argv, cfg=CFG):
    input_path, out_dir = argv[1], argv[2]
    os.makedirs(out_dir, exist_ok=True)
    deadline = START + cfg["budget_hours"] * 3600
    device = "cuda" if torch.cuda.is_available() else "cpu"  # cpu only for smoke tests
    torch.backends.cudnn.benchmark = True  # fixed input size: pick the fastest kernels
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
        history.append({"stage": label, "target_sparsity": sparsity, "public_acc": acc, "K": K,
                        "hours": (time.time() - START) / 3600})
        if acc >= cfg["target_acc"] and (best["K"] is None or K < best["K"]):
            best.update(K=K, acc=acc, stage=label)
            save(model, out_file)
        with open(os.path.join(out_dir, "progress.json"), "w") as f:
            json.dump({"cfg": cfg, "total_weights": total, "best": best, "history": history}, f,
                      indent=1)

    def run_epochs(label, n, lr, sparsity):
        """n epochs with one optimiser and one cosine schedule, a checkpoint
        after each. Returns False if the deadline was hit."""
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg["momentum"], nesterov=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n * steps_per_epoch))
        for e in range(1, n + 1):
            if not train_epoch(model, head, params, masks, opt, sched, scaler, train, cfg, device,
                               rng, deadline):
                return False
            checkpoint(f"{label}.{e}", sparsity)
        return True

    checkpoint("dense", 0.0)  # base_model.pt passes the gate, so a valid file exists early
    if not run_epochs("hinge", cfg["hinge_epochs"], cfg["lr"], 0.0):
        return

    s_f = cfg["final_sparsity"]
    for t in range(1, cfg["stages"] + 1):
        sparsity = s_f * (1 - (1 - t / cfg["stages"]) ** 3)  # cubic schedule
        prune_to(hidden, masks, sparsity, cfg["layer_floor"])
        if not run_epochs(f"stage{t}", cfg["epochs_per_stage"], cfg["lr"], sparsity):
            break
        if history[-1]["public_acc"] < cfg["target_acc"] - 0.02:
            break  # pruned too far for fine-tuning to recover; stop going sparser
    run_epochs("finetune", cfg["finetune_epochs"], cfg["lr"] / 3, history[-1]["target_sparsity"])


if __name__ == "__main__":
    main(sys.argv, dict(CFG, **json.loads(sys.argv[3])) if len(sys.argv) > 3 else CFG)
