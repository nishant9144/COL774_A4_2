# COL774 A4.2 part (a): neural network with a linear SVM on top (hinge loss),
# 1-norm shrink, freezing of zero weights and the backward cascade.
#
# usage: python mmnn_a.py input_path output_path param.txt

import ast
import os
import sys

import numpy as np


def read_params(path):
    with open(path) as f:
        lines = [line.strip() for line in f if line.strip()]
    return {
        "epochs": int(lines[0]),
        "batch_size": int(lines[1]),
        "arch": [int(u) for u in ast.literal_eval(lines[2])],
        "adaptive": int(lines[3]) == 1,
        "eta0": float(lines[4]),
        "activation": int(lines[5]),  # always 1 (tanh)
        "seed": int(lines[6]),
        "lam_head": float(lines[7]),
        "lam_hidden": float(lines[8]),
        "E_w": int(lines[9]),
        "patience": int(lines[10]),
    }


def load_data(input_path):
    with np.load(os.path.join(input_path, "train.npz")) as f:
        X = f["x"].astype(np.float64)
        y = f["y"].astype(np.float64)
    return X, y


def init_weights(arch, seed):
    np.random.seed(seed)
    W = []
    for l in range(len(arch) - 1):
        m, n = arch[l], arch[l + 1]
        W.append(np.float32(np.random.normal(0, 1, (m + 1, n)) * np.sqrt(2 / (m + 1 + n))))
    M = [np.ones_like(w) for w in W]
    return W, M


def forward(W, X):
    # acts[l] is the input of layer l (acts[0] = X); f is the SVM score
    acts = [X]
    for w in W[:-1]:
        acts.append(np.tanh(acts[-1] @ w[1:] + w[0]))
    f = acts[-1] @ W[-1][1:] + W[-1][0]
    return acts, f[:, 0]


def scores(W, X, chunk=50000):
    return np.concatenate([forward(W, X[i:i + chunk])[1] for i in range(0, len(X), chunk)])


def gradients(W, acts, f, y):
    n = len(y)
    # hinge loss: only the examples with y*f < 1 (support vectors) get a gradient
    delta = (-(y * ((y * f) < 1)) / n)[:, None]
    G = [None] * len(W)
    for l in range(len(W) - 1, -1, -1):
        A = acts[l]
        g = np.empty(W[l].shape)
        g[0] = delta.sum(axis=0)
        g[1:] = A.T @ delta
        G[l] = g
        if l > 0:
            delta = (delta @ W[l][1:].T) * (1 - A ** 2)  # tanh'(z) = 1 - tanh(z)^2
    return G


def freeze_and_cascade(W, M):
    L = len(W)
    for l in range(L):
        M[l][1:][W[l][1:] == 0] = 0
    for l in range(L - 1, 0, -1):
        dead = np.all(M[l][1:] == 0, axis=1)
        W[l - 1][:, dead] = 0
        M[l - 1][:, dead] = 0


def train(X, y, p, hook=None):
    # hook(name, W) lets tools/verify_a.py save the checkpoints of the checker
    W, M = init_weights(p["arch"], p["seed"])
    L, N, b = len(W), len(y), p["batch_size"]
    E_w, P = p["E_w"], p["patience"]
    total_weights = sum(w.size for w in W)
    if hook:
        hook("init", W)

    touched = np.zeros(N, dtype=bool)
    e0 = None     # first epoch >= E_w with fewer than N/10 support vectors
    counts = {}   # epoch -> (num_touched, num_frozen)
    trace = []
    it = 0
    for epoch in range(1, p["epochs"] + 1):
        eta = p["eta0"] / np.sqrt(epoch) if p["adaptive"] else p["eta0"]

        for s in range(0, N, b):
            acts, f = forward(W, X[s:s + b])
            G = gradients(W, acts, f, y[s:s + b])
            for l in range(L):
                W[l] -= eta * (G[l] * M[l])
                if epoch >= E_w:
                    lam = p["lam_head"] if l == L - 1 else p["lam_hidden"]
                    c = np.float32(eta * lam)
                    V = W[l][1:]
                    W[l][1:] = np.sign(V) * np.maximum(np.abs(V) - c, np.float32(0))
            it += 1
            if hook and it <= 2:
                hook(f"iter{it}", W)
            if hook and epoch == E_w and s == 0:
                hook("shrink1", W)

        if epoch >= E_w:
            freeze_and_cascade(W, M)
        if hook and epoch == 1:
            hook("epoch1", W)
        if hook and epoch == E_w:
            hook("freeze1", W)

        # stopping criterion, only recorded in trace.txt
        sv = (y * scores(W, X)) < 1
        num_sv = int(sv.sum())
        num_frozen = int(sum((m == 0).sum() for m in M))
        if e0 is None and epoch >= E_w and 10 * num_sv < N:
            e0 = epoch
        num_touched = 0
        if e0 is not None:
            touched |= sv
            num_touched = int(touched.sum())
        counts[epoch] = (num_touched, num_frozen)

        stop = 0
        if e0 is not None and epoch >= e0 + P:
            old_touched, old_frozen = counts[epoch - P]
            if 200 * (num_touched - old_touched) < N and 200 * (num_frozen - old_frozen) < total_weights:
                stop = 1
        trace.append(f"{epoch} {num_sv} {num_touched} {num_frozen} {stop}")

    if hook:
        hook("final", W)
    return W, trace


def main():
    input_path, output_path, param_path = sys.argv[1], sys.argv[2], sys.argv[3]
    p = read_params(param_path)
    X, y = load_data(input_path)
    W, trace = train(X, y, p)

    os.makedirs(output_path, exist_ok=True)
    for l, w in enumerate(W, 1):
        np.save(os.path.join(output_path, f"w_{l}.npy"), w)
    with open(os.path.join(output_path, "trace.txt"), "w") as f:
        f.write("\n".join(trace) + "\n")


if __name__ == "__main__":
    main()
