"""COL774 A4.2 part (a): deterministic maximum-margin sparse neural network.

    python mmnn_a.py input_path output_path param.txt

Trains a tanh network whose last layer is a linear SVM (hinge loss, 1-norm
margin constraint via soft-thresholding), with freezing of zero weights and the
backward cascade (Algorithm 1 of the statement). Writes w_1.npy ... w_L.npy
(float32, bias in row 0) and trace.txt to output_path.
"""

import ast
import os
import sys

import numpy as np


def read_params(path):
    """The 11-line param.txt, returned as a dict."""
    with open(path) as f:
        rows = [ln.strip() for ln in f if ln.strip()]
    return {
        "epochs": int(rows[0]),
        "batch_size": int(rows[1]),
        "arch": [int(u) for u in ast.literal_eval(rows[2])],
        "adaptive": int(rows[3]) == 1,
        "eta0": float(rows[4]),
        "activation": int(rows[5]),
        "seed": int(rows[6]),
        "lam_head": float(rows[7]),
        "lam_hidden": float(rows[8]),
        "E_w": int(rows[9]),
        "patience": int(rows[10]),
    }


def load_data(input_path):
    with np.load(os.path.join(input_path, "train.npz")) as f:
        X = f["x"].astype(np.float64)
        y = f["y"].astype(np.float64)
    return X, y


def init_weights(arch, seed):
    """Xavier initialisation, exactly as specified (float32, bias in row 0)."""
    np.random.seed(seed)
    W = []
    for l in range(len(arch) - 1):
        m, n = arch[l], arch[l + 1]
        W.append(np.float32(np.random.normal(0, 1, (m + 1, n)) * np.sqrt(2 / (m + 1 + n))))
    M = [np.ones_like(w) for w in W]
    return W, M


def forward(W, X):
    """Activations A^(0..L-1) (tanh hidden layers) and the scores f, all float64."""
    acts = [X]
    A = X
    for w in W[:-1]:
        A = np.tanh(A @ w[1:] + w[0])
        acts.append(A)
    f = (A @ W[-1][1:] + W[-1][0])[:, 0]
    return acts, f


def scores(W, X, chunk=50000):
    """Scores f for a large X, in chunks to bound memory."""
    return np.concatenate([forward(W, X[s:s + chunk])[1] for s in range(0, len(X), chunk)])


def gradients(W, acts, f, y):
    """Gradients of the hinge loss H for every layer (Eqs. 5, 6 and 12)."""
    n = len(y)
    delta = (-(y * ((y * f) < 1)) / n)[:, None]  # Eq. (12)
    G = [None] * len(W)
    for l in range(len(W) - 1, -1, -1):
        A = acts[l]
        g = np.empty(W[l].shape)
        g[0] = delta.sum(axis=0)
        g[1:] = A.T @ delta
        G[l] = g
        if l > 0:
            delta = (delta @ W[l][1:].T) * (1 - A ** 2)  # Eq. (6), g'(Z) = 1 - A^2
    return G


def freeze_and_cascade(W, M):
    L = len(W)
    for l in range(L):  # 1. freeze the zeros
        M[l][1:][W[l][1:] == 0] = 0
    for l in range(L - 1, 0, -1):  # 2. cascade, head first
        dead = np.all(M[l][1:] == 0, axis=1)
        W[l - 1][:, dead] = 0
        M[l - 1][:, dead] = 0


class StoppingTrace:
    """Bookkeeping for the stopping criterion of Section B.6 (trace.txt)."""

    def __init__(self, N, W_tot, E_w, patience):
        self.N, self.W_tot, self.E_w, self.P = N, W_tot, E_w, patience
        self.e0 = None
        self.touched = np.zeros(N, dtype=bool)
        self.hist = {}  # epoch -> (num_touched, num_frozen)
        self.lines = []

    def record(self, epoch, sv_mask, num_frozen):
        num_sv = int(sv_mask.sum())
        if self.e0 is None and epoch >= self.E_w and 10 * num_sv < self.N:
            self.e0 = epoch
        num_touched = 0
        if self.e0 is not None:
            self.touched |= sv_mask
            num_touched = int(self.touched.sum())
        self.hist[epoch] = (num_touched, num_frozen)
        stop = 0
        if self.e0 is not None and epoch >= self.e0 + self.P:
            t_prev, f_prev = self.hist[epoch - self.P]
            if (200 * (num_touched - t_prev) < self.N
                    and 200 * (num_frozen - f_prev) < self.W_tot):
                stop = 1
        self.lines.append(f"{epoch} {num_sv} {num_touched} {num_frozen} {stop}")


def train(X, y, p, hook=None):
    """Algorithm 1. `hook(tag, W)` is an optional debugging callback that is
    called at the checkpoints of the checker archive; it is unused by main()."""
    W, M = init_weights(p["arch"], p["seed"])
    L, N, b = len(W), len(y), p["batch_size"]
    trace = StoppingTrace(N, sum(w.size for w in W), p["E_w"], p["patience"])
    if hook:
        hook("init", W)

    it = 0
    for epoch in range(1, p["epochs"] + 1):
        eta = p["eta0"] / np.sqrt(epoch) if p["adaptive"] else p["eta0"]
        for s in range(0, N, b):
            acts, f = forward(W, X[s:s + b])
            G = gradients(W, acts, f, y[s:s + b])
            for l in range(L):
                W[l] -= eta * (G[l] * M[l])  # masked gradient step, in place
                if epoch >= p["E_w"]:
                    lam = p["lam_head"] if l == L - 1 else p["lam_hidden"]
                    c = np.float32(eta * lam)
                    V = W[l][1:]
                    W[l][1:] = np.sign(V) * np.maximum(np.abs(V) - c, np.float32(0))
            it += 1
            if hook:
                if it <= 2:
                    hook(f"iter{it}", W)
                if epoch == p["E_w"] and s == 0:
                    hook("shrink1", W)
        if epoch >= p["E_w"]:
            freeze_and_cascade(W, M)
        if hook:
            if epoch == 1:
                hook("epoch1", W)
            if epoch == p["E_w"]:
                hook("freeze1", W)

        sv = (y * scores(W, X)) < 1
        trace.record(epoch, sv, int(sum((m == 0).sum() for m in M)))

    if hook:
        hook("final", W)
    return W, trace.lines


def main(argv):
    input_path, output_path, param_path = argv[1], argv[2], argv[3]
    p = read_params(param_path)
    X, y = load_data(input_path)
    W, trace_lines = train(X, y, p)
    os.makedirs(output_path, exist_ok=True)
    for l, w in enumerate(W, 1):
        np.save(os.path.join(output_path, f"w_{l}.npy"), w)
    with open(os.path.join(output_path, "trace.txt"), "w") as f:
        f.write("\n".join(trace_lines) + "\n")


if __name__ == "__main__":
    main(sys.argv)
