import time

START = time.time()

import os
import sys

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np

CFG = {
    "arch": [10, 64, 32, 1],
    "batch_size": 64,
    "eta0": 1.0,
    "warmup_epochs": 8,
    "sparse_epochs": 16,
    "lam_head": 0.002,
    "lam_hidden": 0.0001,
    "prune_rounds": 3,
    "finetune_epochs": 2,
    "finetune_eta": 0.05,
    "budget": 480.0,
    "test_size": 20000,
}


def init_weights(arch, rng):
    W = []
    for m, n in zip(arch[:-1], arch[1:]):
        W.append((rng.standard_normal((m + 1, n)) * np.sqrt(2 / (m + 1 + n))).astype(np.float32))
    return W, [np.ones_like(w) for w in W]


def forward(W, X):
    acts = [X]
    for w in W[:-1]:
        acts.append(np.tanh(acts[-1] @ w[1:] + w[0]))
    return acts, (acts[-1] @ W[-1][1:] + W[-1][0])[:, 0]


def scores(W, X, chunk=50000):
    return np.concatenate([forward(W, X[i:i + chunk])[1] for i in range(0, len(X), chunk)])


def mistakes(f, y):
    return int(np.sum(np.where(f >= 0, 1, -1) != y))


def errors(W, X, y):
    return mistakes(scores(W, X), y)


def nonzero(W):
    return int(sum(np.count_nonzero(w) for w in W))


def gradients(W, acts, f, y):
    n = len(y)
    delta = (-(y * ((y * f) < 1)) / n).astype(np.float32)[:, None]
    G = [None] * len(W)
    for l in range(len(W) - 1, -1, -1):
        A = acts[l]
        g = np.empty_like(W[l])
        g[0] = delta.sum(axis=0)
        g[1:] = A.T @ delta
        G[l] = g
        if l > 0:
            delta = (delta @ W[l][1:].T) * (1 - A * A)
    return G


def shrink(w, c):
    V = w[1:]
    w[1:] = np.sign(V) * np.maximum(np.abs(V) - c, 0)


def freeze_and_cascade(W, M):
    L = len(W)
    for l in range(L):
        M[l][1:][W[l][1:] == 0] = 0
        W[l] *= M[l]
    for l in range(L - 1):
        const = np.all(M[l][1:] == 0, axis=0)
        if const.any():
            W[l + 1][0] += np.tanh(W[l][0, const]) @ W[l + 1][1:][const]
            M[l + 1][0][W[l + 1][0] != 0] = 1
            W[l][0, const] = 0
            M[l][0, const] = 0
            W[l + 1][1:][const] = 0
            M[l + 1][1:][const] = 0
    for l in range(L - 1, 0, -1):
        dead = np.all(M[l][1:] == 0, axis=1)
        W[l - 1][:, dead] = 0
        M[l - 1][:, dead] = 0


def write_weights(out_dir, W):
    for l, w in enumerate(W, 1):
        tmp = os.path.join(out_dir, f".w_{l}.npy.tmp")
        with open(tmp, "wb") as f:
            np.save(f, w.astype(np.float32))
        os.replace(tmp, os.path.join(out_dir, f"w_{l}.npy"))


def write_params(out_dir, cfg, epochs, seed):
    rows = [epochs, cfg["batch_size"], str(cfg["arch"]).replace(" ", ""), 1, cfg["eta0"], 1,
            seed, cfg["lam_head"], cfg["lam_hidden"], cfg["warmup_epochs"] + 1, 0]
    tmp = os.path.join(out_dir, ".my_params.txt.tmp")
    with open(tmp, "w") as f:
        f.write("\n".join(str(r) for r in rows) + "\n")
    os.replace(tmp, os.path.join(out_dir, "my_params.txt"))


class Best:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.S = float("inf")
        self.stats = None

    def offer(self, W, S, Mv, K, cfg, restart, epochs):
        if S < self.S:
            self.S = S
            self.stats = (S, Mv, K, restart, epochs)
            write_weights(self.out_dir, W)
            write_params(self.out_dir, cfg, epochs, restart)


class Trainer:
    def __init__(self, cfg, data, best, restart, deadline):
        self.cfg, self.best, self.restart, self.deadline = cfg, best, restart, deadline
        self.X, self.y, self.Xv, self.yv = data
        self.rng = np.random.default_rng(restart)
        self.W, self.M = init_weights(cfg["arch"], self.rng)
        self.epochs_done = 0
        self.history = []

    def out_of_time(self):
        return time.time() > self.deadline

    def lr(self):
        return self.cfg["eta0"] / np.sqrt(self.epochs_done + 1)

    def epoch(self, eta, lam_head=0.0, lam_hidden=0.0):
        W, M, L, b = self.W, self.M, len(self.W), self.cfg["batch_size"]
        order = self.rng.permutation(len(self.y))
        for s in range(0, len(order), b):
            if s % (200 * b) == 0 and self.out_of_time():
                return False
            idx = order[s:s + b]
            acts, f = forward(W, self.X[idx])
            G = gradients(W, acts, f, self.y[idx])
            for l in range(L):
                W[l] -= np.float32(eta) * (G[l] * M[l])
                lam = lam_head if l == L - 1 else lam_hidden
                if lam > 0:
                    shrink(W[l], np.float32(eta * lam))
        self.epochs_done += 1
        return True

    def evaluate(self, stage):
        Mv = errors(self.W, self.Xv, self.yv) * self.cfg["test_size"] / len(self.yv)
        K = nonzero(self.W)
        self.history.append((stage, self.epochs_done, Mv, K, Mv + K))
        self.best.offer(self.W, Mv + K, Mv, K, self.cfg, self.restart, self.epochs_done)

    def prune(self):
        X, y, W, M = self.X, self.y, self.W, self.M
        L = len(W)
        allowed = len(y) / self.cfg["test_size"]

        A, Z = [X], []
        for l in range(L):
            Z.append(A[l] @ W[l][1:] + W[l][0])
            if l < L - 1:
                A.append(np.tanh(Z[l]))
        current = mistakes(Z[-1][:, 0], y)

        candidates = sorted((abs(float(W[l][i, j])), l, i, j)
                            for l in range(L) for i, j in zip(*np.nonzero(W[l])))
        for _, l, i, j in candidates:
            if self.out_of_time():
                break
            w = W[l][i, j]
            if w == 0:
                continue

            zj = Z[l][:, j] - (w * A[l][:, i - 1] if i > 0 else w)
            f, new_Z, new_A = zj, [], []
            if l < L - 1:
                aj = np.tanh(zj)
                f = Z[l + 1] + np.outer(aj - A[l + 1][:, j], W[l + 1][j + 1])
                new_Z.append(f)
                for k in range(l + 2, L):
                    new_A.append(np.tanh(f))
                    f = new_A[-1] @ W[k][1:] + W[k][0]
                    new_Z.append(f)
                f = f[:, 0]

            e = mistakes(f, y)
            if e - current < allowed:
                current = e
                W[l][i, j] = M[l][i, j] = 0
                Z[l][:, j] = zj
                if l < L - 1:
                    A[l + 1][:, j] = aj
                Z[l + 1:], A[l + 2:] = new_Z, new_A
                freeze_and_cascade(W, M)

    def run(self):
        cfg = self.cfg
        for _ in range(cfg["warmup_epochs"]):
            if not self.epoch(self.lr()):
                return
            self.evaluate("warmup")

        for _ in range(cfg["sparse_epochs"]):
            if not self.epoch(self.lr(), cfg["lam_head"], cfg["lam_hidden"]):
                return
            freeze_and_cascade(self.W, self.M)
            self.evaluate("sparse")

        for _ in range(cfg["prune_rounds"]):
            self.prune()
            self.evaluate("prune")
            for _ in range(cfg["finetune_epochs"]):
                if not self.epoch(cfg["finetune_eta"]):
                    return
                self.evaluate("finetune")


def load(path):
    with np.load(path) as f:
        return f["x"].astype(np.float32), f["y"].astype(np.float32)


def main(argv, cfg=CFG):
    input_path, out_dir = argv[1], argv[2]
    deadline = START + cfg["budget"]
    os.makedirs(out_dir, exist_ok=True)

    X, y = load(os.path.join(input_path, "train.npz"))
    test_path = os.path.join(input_path, "public_test.npz")
    if os.path.exists(test_path):
        Xv, yv = load(test_path)
    else:
        Xv, yv, X, y = X[-20000:], y[-20000:], X[:-20000], y[:-20000]
    data = (X, y, Xv, yv)

    best = Best(out_dir)
    trainers = []
    restart = 0
    while time.time() < deadline:
        t = Trainer(cfg, data, best, restart, deadline)
        if restart == 0:
            t.evaluate("init")
        t.run()
        trainers.append(t)
        restart += 1
    return best, trainers


if __name__ == "__main__":
    main(sys.argv)
