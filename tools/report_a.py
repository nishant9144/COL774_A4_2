"""Part (a) report experiments: train with mmnn_a.py on a param.txt (with
optional overrides, or with the logistic loss of Assignment 2 in place of the
SVM head) and record after every epoch what the report plots.

    python tools/report_a.py <synthetic_binary dir> <param.txt> <out.json> ['<json overrides>'] [logistic]

mmnn_a.py is not modified. Its training loop calls scores() on the whole
training set once per epoch (after freezing, for trace.txt); that call is
wrapped to take the measurements. The overrides use the keys of
mmnn_a.read_params, e.g. '{"lam_head": 0.004}' or '{"E_w": 1000}'.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mmnn_a  # noqa: E402

SCORES, GRADIENTS = mmnn_a.scores, mmnn_a.gradients


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


def logistic_gradients(W, acts, f, y):
    """Gradients of the mean logistic loss of a sigmoid output unit with
    labels t = (y + 1) / 2. Its output error is (sigmoid(f) - t) / n.
    mmnn_a.gradients back-propagates -y * 1[y f < 1] / n; with f = 0 every
    example passes the test, so y = t - sigmoid(f) gives exactly that output
    error, and the rest of back-propagation is shared."""
    return GRADIENTS(W, acts, np.zeros_like(f), (y + 1) / 2 - sigmoid(f))


class Recorder:
    def __init__(self, p, X, y, Xv, yv):
        self.p, self.X, self.y, self.Xv, self.yv = p, X, y, Xv, yv
        self.rows = []

    def scores(self, W, X, chunk=50000):
        f = SCORES(W, X, chunk)
        if X is self.X:  # the once-per-epoch call on the training set
            self.record(W, f)
        return f

    def record(self, W, f):
        p, y = self.p, self.y
        m = y * f
        hinge = float(np.mean(np.maximum(0, 1 - m)))
        l1_head = float(np.abs(W[-1][1:]).sum())
        l1_hidden = float(sum(np.abs(w[1:]).sum() for w in W[:-1]))
        fv = SCORES(W, self.Xv)
        self.rows.append({
            "epoch": len(self.rows) + 1,
            "hinge": hinge,
            "J": hinge + p["lam_head"] * l1_head + p["lam_hidden"] * l1_hidden,
            "logistic": float(np.mean(np.logaddexp(0, -m))),
            "train_acc": float(np.mean(np.where(f >= 0, 1, -1) == y)),
            "val_acc": float(np.mean(np.where(fv >= 0, 1, -1) == self.yv)),
            "nonzero": [int(np.count_nonzero(w)) for w in W],
            "zeros": [int(w.size - np.count_nonzero(w)) for w in W],
            "head_nonzero": int(np.count_nonzero(W[-1][1:])),
        })


def main(data_dir, param_path, out_path, overrides="{}", mode="svm"):
    p = dict(mmnn_a.read_params(param_path), **json.loads(overrides))
    X, y = mmnn_a.load_data(data_dir)
    with np.load(os.path.join(data_dir, "public_test.npz")) as f:
        Xv, yv = f["x"].astype(np.float64), f["y"].astype(np.float64)
    rec = Recorder(p, X, y, Xv, yv)
    mmnn_a.scores = rec.scores
    if mode == "logistic":
        mmnn_a.gradients = logistic_gradients
    W, lines = mmnn_a.train(X, y, p)
    for row, line in zip(rec.rows, lines):  # trace.txt: epoch num_sv num_touched num_frozen stop
        _, row["num_sv"], row["num_touched"], row["num_frozen"], row["stop"] = map(int, line.split())
    stops = [r["epoch"] for r in rec.rows if r["stop"]]
    result = {"params": p, "loss": mode, "sizes": [int(w.size) for w in W],
              "stop_epoch": stops[0] if stops else None, "epochs": rec.rows}
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:6])
