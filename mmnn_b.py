"""COL774 A4.2 part (b): accurate sparse max-margin network (competitive).

    python mmnn_b.py input_path output_path

Objective: minimise S = M + K on a hidden test set, where M is the number of
misclassified examples and K the number of non-zero weights (biases included).
Everything is learned from the data in input_path within a hard wall-clock
budget; the best network seen so far is always on disk.

Method (numpy only; hinge loss on a linear SVM head, tanh hidden units):
  1. warm-up: plain max-margin training of a dense network (shuffled SGD);
  2. constraint phase: per-iteration soft-thresholding (1-norm margin on the
     head, 1-norm penalty on the hidden layers), then freezing of zero weights
     and the backward cascade at the end of every epoch;
  3. prune / fine-tune rounds: a weight is frozen at zero when removing it
     costs fewer training mistakes than one expected test mistake (one weight
     costs as much as one mistake in S), then the surviving weights are
     fine-tuned with the hinge loss and no shrink.
Steps 1-3 are restarted from new random weights until the time budget is
used. After every epoch or prune the network is scored on public_test.npz
(S = M + K, M scaled to the 20,000-row test set) and written to output_path
if it is the best so far, so a valid network is always on disk.
"""

import time

START = time.time()  # as close to process start as possible

import os  # noqa: E402
import sys  # noqa: E402

# the matrices are tiny: one BLAS thread is as fast and much cheaper
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

CFG = {
    "arch": [10, 64, 32, 1],  # the same for every restart (line 3 of my_params.txt)
    "batch_size": 64,
    "eta0": 1.0,              # eta = eta0 / sqrt(epoch), epochs counted per restart
    "warmup_epochs": 8,       # epochs without shrink
    "sparse_epochs": 16,      # epochs with shrink, freezing and cascade
    "lam_head": 0.002,
    "lam_hidden": 0.0001,
    "prune_rounds": 3,
    "finetune_epochs": 2,
    "finetune_eta": 0.05,
    "budget": 480.0,          # seconds from process start (the run is killed at 600)
    "test_size": 20000,       # rows of the hidden test set: one mistake = one weight
}


# ----------------------------------------------------------------------------
# network

def init_weights(arch, rng):
    """Xavier initialisation (random, independent of the data), bias in row 0."""
    W = []
    for m, n in zip(arch[:-1], arch[1:]):
        W.append((rng.standard_normal((m + 1, n)) * np.sqrt(2 / (m + 1 + n))).astype(np.float32))
    return W, [np.ones_like(w) for w in W]


def forward(W, X):
    acts = [X]
    A = X
    for w in W[:-1]:
        A = np.tanh(A @ w[1:] + w[0])
        acts.append(A)
    return acts, (A @ W[-1][1:] + W[-1][0])[:, 0]


def scores(W, X, chunk=50000):
    return np.concatenate([forward(W, X[s:s + chunk])[1] for s in range(0, len(X), chunk)])


def mistakes(f, y):
    """Misclassified examples: the prediction is +1 where f >= 0, else -1."""
    return int(np.sum(np.where(f >= 0, 1, -1) != y))


def errors(W, X, y):
    return mistakes(scores(W, X), y)


def nonzero(W):
    return int(sum(np.count_nonzero(w) for w in W))


def gradients(W, acts, f, y):
    """Hinge-loss gradients, Eqs. (5), (6) and (12) of the statement."""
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


def shrink(w, c, rows=slice(1, None)):
    V = w[rows]
    w[rows] = np.sign(V) * np.maximum(np.abs(V) - c, 0)


def freeze_and_cascade(W, M):
    """Freeze exact zeros, fold constant units forward, then remove dead
    units from the head backwards.

    A unit whose inputs are all frozen outputs the constant tanh(bias) (0 if
    its bias is 0): that constant is added to the biases of the next layer and
    the unit removed. A unit whose outgoing weights are all frozen is dead
    (Algorithm 1)."""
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


# ----------------------------------------------------------------------------
# training

class Best:
    """The best network seen so far (by validation S), kept on disk."""

    def __init__(self, out_dir):
        self.out_dir, self.S = out_dir, float("inf")
        self.stats = None  # (S, M, K, restart, epochs)

    def offer(self, W, S, Mv, K, cfg, restart, epochs):
        if S < self.S:
            self.S, self.stats = S, (S, Mv, K, restart, epochs)
            write_weights(self.out_dir, W)
            write_params(self.out_dir, cfg, epochs, restart)


class Trainer:
    """One restart: warm-up, constraint phase, prune / fine-tune rounds."""

    def __init__(self, cfg, data, best, restart, deadline):
        self.cfg, self.best, self.restart, self.deadline = cfg, best, restart, deadline
        self.X, self.y, self.Xv, self.yv = data
        self.rng = np.random.default_rng(restart)
        self.W, self.M = init_weights(cfg["arch"], self.rng)
        self.epochs_done = 0
        self.history = []  # (stage, epoch, M_val, K, S)

    def out_of_time(self):
        return time.time() > self.deadline

    def epoch(self, eta, lam_head=0.0, lam_hidden=0.0):
        """One shuffled pass of masked SGD, with the shrink when a lambda is
        positive. Returns False if the deadline was hit."""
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
        """Score on the validation set and offer the network as the best."""
        Mv = errors(self.W, self.Xv, self.yv) * self.cfg["test_size"] / len(self.yv)
        K = nonzero(self.W)
        self.history.append((stage, self.epochs_done, Mv, K, Mv + K))
        self.best.offer(self.W, Mv + K, Mv, K, self.cfg, self.restart, self.epochs_done)

    def prune(self):
        """Greedy pruning: visit the weights from the smallest and freeze one
        at zero when that costs fewer training mistakes than one test mistake
        is worth. Removing one weight changes one column of one layer, so its
        effect is computed from cached activations, not a full forward pass."""
        X, y, W, M = self.X, self.y, self.W, self.M
        L = len(W)
        tol = len(y) / self.cfg["test_size"]
        A, Z = [X], []  # input A[l] and pre-activation Z[l] of every layer
        for l in range(L):
            Z.append(A[l] @ W[l][1:] + W[l][0])
            if l < L - 1:
                A.append(np.tanh(Z[l]))
        base = mistakes(Z[-1][:, 0], y)
        cands = sorted((abs(float(W[l][i, j])), l, i, j)
                       for l in range(L) for i, j in zip(*np.nonzero(W[l])))
        for _, l, i, j in cands:
            if self.out_of_time():
                break
            w = W[l][i, j]
            if w == 0:  # already removed by a cascade
                continue
            zj = Z[l][:, j] - (w * A[l][:, i - 1] if i > 0 else w)  # new column j of Z[l]
            f, newZ, newA = zj, [], []  # newZ, newA: new Z[l+1:] and A[l+2:]
            if l < L - 1:
                aj = np.tanh(zj)
                f = Z[l + 1] + np.outer(aj - A[l + 1][:, j], W[l + 1][j + 1])
                newZ.append(f)
                for k in range(l + 2, L):
                    newA.append(np.tanh(f))
                    f = newA[-1] @ W[k][1:] + W[k][0]
                    newZ.append(f)
                f = f[:, 0]
            e = mistakes(f, y)
            if e - base < tol:
                base = e
                W[l][i, j] = M[l][i, j] = 0
                Z[l][:, j] = zj
                if l < L - 1:
                    A[l + 1][:, j] = aj
                Z[l + 1:], A[l + 2:] = newZ, newA
                freeze_and_cascade(W, M)  # dead units do not change the output

    def run(self):
        cfg = self.cfg
        lr = lambda: cfg["eta0"] / np.sqrt(self.epochs_done + 1)  # noqa: E731
        for _ in range(cfg["warmup_epochs"]):
            if not self.epoch(lr()):
                return
            self.evaluate("warmup")
        for _ in range(cfg["sparse_epochs"]):
            if not self.epoch(lr(), cfg["lam_head"], cfg["lam_hidden"]):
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


# ----------------------------------------------------------------------------
# I/O

def write_weights(out_dir, W):
    """Atomic writes, so a kill at any moment leaves a consistent set."""
    for l, w in enumerate(W, 1):
        tmp = os.path.join(out_dir, f".w_{l}.npy.tmp")
        with open(tmp, "wb") as f:
            np.save(f, w.astype(np.float32))
        os.replace(tmp, os.path.join(out_dir, f"w_{l}.npy"))


def write_params(out_dir, cfg, epochs, seed):
    """my_params.txt in the 11-line param.txt order. Lines 3 and 6 rebuild the
    network; the rest documents the run (E_w = first constraint epoch; the
    stopping rule is the fixed schedule, so P is unused and written as 0)."""
    rows = [epochs, cfg["batch_size"], str(cfg["arch"]).replace(" ", ""), 1, cfg["eta0"], 1,
            seed, cfg["lam_head"], cfg["lam_hidden"], cfg["warmup_epochs"] + 1, 0]
    tmp = os.path.join(out_dir, ".my_params.txt.tmp")
    with open(tmp, "w") as f:
        f.write("\n".join(str(r) for r in rows) + "\n")
    os.replace(tmp, os.path.join(out_dir, "my_params.txt"))


def load(path):
    with np.load(path) as f:
        return f["x"].astype(np.float32), f["y"].astype(np.float32)


def main(argv, cfg=CFG):
    input_path, out_dir = argv[1], argv[2]
    deadline = START + cfg["budget"]
    os.makedirs(out_dir, exist_ok=True)
    X, y = load(os.path.join(input_path, "train.npz"))
    vpath = os.path.join(input_path, "public_test.npz")
    if os.path.exists(vpath):
        Xv, yv = load(vpath)
    else:  # hold out part of the training set
        Xv, yv, X, y = X[-20000:], y[-20000:], X[:-20000], y[:-20000]
    data = (X, y, Xv, yv)

    best = Best(out_dir)
    trainers = []
    restart = 0
    while time.time() < deadline:
        t = Trainer(cfg, data, best, restart, deadline)
        if restart == 0:  # a valid (random) network on disk from the start
            t.evaluate("init")
        t.run()
        trainers.append(t)
        restart += 1
    return best, trainers


if __name__ == "__main__":
    main(sys.argv)
