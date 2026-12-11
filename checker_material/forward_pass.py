"""Forward pass of a part (b) network, exactly as we run it on the private test set.

    python forward_pass.py <weights_dir> <my_params.txt> <data.npz> [<predictions.npy>]

weights_dir     the directory holding w_1.npy, w_2.npy, ... (your output_path)
my_params.txt   your my_params.txt. Line 3 (the architecture) and line 6 (the
                hidden activation, always 1 = tanh) are used to rebuild the network
data.npz        for example synthetic_binary/public_test.npz (arrays x and y)
predictions.npy optional: where to save the predicted labels (+1 / -1)

The network is rebuilt layer by layer as Z = [1 A] W (bias in row 0 of each
weight matrix), tanh after every hidden layer and no activation on the single
output unit f. The prediction is +1 where f >= 0 and -1 where f < 0. If the file
has labels, the script prints

  M  the number of misclassified examples
  K  the number of non-zero entries over all weight files, biases included
  S  = M + K, the part (b) objective (lower is better)

Grading computes M, K and S in exactly this way on the hidden test set that goes
with the hidden training set your program is run on (see the statement).
Only numpy is needed.
"""

import ast
import sys
from pathlib import Path

import numpy as np


def read_my_params(path):
    """Architecture (line 3) and hidden activation (line 6), read by line position."""
    rows = [ln.strip() for ln in Path(path).read_text().splitlines()]
    if len(rows) < 6:
        raise ValueError(f"{path} has {len(rows)} lines, but lines 3 and 6 are needed")
    arch = [int(u) for u in ast.literal_eval(rows[2])]
    act = int(float(rows[5]))
    return arch, act


def load_weights(weights_dir, arch):
    """w_1.npy ... w_L.npy as float64, checked against the architecture."""
    W = []
    for l in range(1, len(arch)):
        f = Path(weights_dir) / f"w_{l}.npy"
        w = np.load(f)
        want = (arch[l - 1] + 1, arch[l])
        if w.shape != want:
            raise ValueError(f"{f.name} has shape {w.shape}, expected {want} "
                             f"(row 0 is the bias)")
        if not np.all(np.isfinite(w)):
            raise ValueError(f"{f.name} contains NaN or inf")
        W.append(w.astype(np.float64))
    return W


def scores(W, X):
    """The output score f of every row of X."""
    A = np.asarray(X, dtype=np.float64)
    for l, w in enumerate(W):
        Z = A @ w[1:] + w[0]
        A = Z if l == len(W) - 1 else np.tanh(Z)
    return A[:, 0]


def predict(W, X):
    return np.where(scores(W, X) >= 0, 1, -1)


def count_nonzero(W):
    return int(sum(np.count_nonzero(w) for w in W))


def evaluate(weights_dir, my_params, data_npz):
    """(predictions, M or None, K, n_rows) for one data file."""
    arch, act = read_my_params(my_params)
    if act != 1:
        raise ValueError(f"line 6 of {my_params} is {act}, but the hidden activation is "
                         f"always 1 (tanh) in this assignment")
    if arch[-1] != 1:
        raise ValueError(f"the architecture {arch} must end with a single output unit")
    W = load_weights(weights_dir, arch)
    with np.load(data_npz) as f:
        X = f["x"]
        y = f["y"] if "y" in f.files else None
    if X.shape[1] != arch[0]:
        raise ValueError(f"the data has {X.shape[1]} features but the architecture "
                         f"starts with {arch[0]}")
    pred = predict(W, X)
    M = None if y is None else int(np.sum(pred != y))
    return pred, M, count_nonzero(W), len(pred)


def main(argv):
    if len(argv) not in (4, 5):
        print(__doc__)
        return 2
    try:
        pred, M, K, n = evaluate(argv[1], argv[2], argv[3])
    except (OSError, ValueError, SyntaxError) as e:
        print(f"error: {e}")
        return 1
    if len(argv) == 5:
        np.save(argv[4], pred.astype(np.int64))
        print(f"predictions written to {argv[4]}")
    print(f"rows {n}")
    print(f"K (non-zero weights)   = {K}")
    if M is not None:
        print(f"M (misclassified)      = {M}   (accuracy {1 - M / n:.4f})")
        print(f"S = M + K              = {M + K}   (lower is better)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
