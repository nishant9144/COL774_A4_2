"""Experiment (not used by mmnn_b.py): run one restart of the part (b) pipeline,
then try to remove every first-layer unit that still reads several inputs
(zero it, fine-tune, revert unless the validation S went down), then prune and
fine-tune once more. Prints the layer-1 fan-ins and S before and after.

    python tools/unit_pass_b.py <synthetic_binary dir> <seed>

See docs/part_b_experiments.md, section 6, for the results and why this was
not adopted.
"""

import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mmnn_b  # noqa: E402


def fan_in(t):
    """Number of live inputs of every live first-layer unit."""
    live = (t.W[0] != 0).any(axis=0)
    return sorted((t.W[0][1:] != 0).sum(axis=0)[live].tolist())


def remove_units(t):
    cfg = t.cfg
    S = t.history[-1][4]
    for j in range(t.W[0].shape[1]):
        if np.count_nonzero(t.M[0][1:, j]) < 2:
            continue
        saved = [w.copy() for w in t.W], [m.copy() for m in t.M]
        t.W[0][:, j] = 0
        t.M[0][:, j] = 0
        mmnn_b.freeze_and_cascade(t.W, t.M)
        for _ in range(cfg["finetune_epochs"]):
            t.epoch(cfg["finetune_eta"])
        t.evaluate("unit")
        if t.history[-1][4] < S:
            S = t.history[-1][4]
        else:
            t.W, t.M = saved


def main(data_dir, seed):
    X, y = mmnn_b.load(os.path.join(data_dir, "train.npz"))
    Xv, yv = mmnn_b.load(os.path.join(data_dir, "public_test.npz"))
    t = mmnn_b.Trainer(mmnn_b.CFG, (X, y, Xv, yv), mmnn_b.Best(tempfile.mkdtemp()), seed,
                       time.time() + 1e9)
    t.run()
    print(f"seed {seed} pipeline: S {t.history[-1][4]:.0f} K {t.history[-1][3]}  fan-in {fan_in(t)}")
    start = time.time()
    remove_units(t)
    t.prune()
    t.evaluate("prune")
    for _ in range(t.cfg["finetune_epochs"]):
        t.epoch(t.cfg["finetune_eta"])
        t.evaluate("finetune")
    print(f"seed {seed} unit pass: S {t.history[-1][4]:.0f} K {t.history[-1][3]}  fan-in {fan_in(t)}"
          f"  (+{time.time() - start:.0f} s)")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
