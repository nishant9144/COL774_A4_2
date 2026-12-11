"""Check a part (b) output directory the way it will be scored.

    python check_part_b.py <your_output_dir> <path>/synthetic_binary

your_output_dir is where mmnn_b.py wrote w_1.npy, w_2.npy, ... and
my_params.txt. The second argument is the synthetic_binary directory of the
dataset archive (it must contain public_test.npz). Keep forward_pass.py next to
this script: the forward pass is done by it, exactly as in grading.

Checks my_params.txt (11 lines, line 3 an architecture that starts with 10 and
ends with 1, line 6 equal to 1 for tanh), the weight files (one per layer, shapes
matching line 3, finite values, nothing extra), then prints on the public test set

  M  the number of misclassified examples
  K  the number of non-zero entries over all weight files, biases included
  S  = M + K, the part (b) objective: lower is better

Grading runs mmnn_b.py on a hidden training set (same construction, another seed,
possibly a different labelling of the cells) and computes S in the same way on
the matching hidden test set (also 20,000 rows).
For comparison, the part (a) example network (example_long_run) has
M = 33, K = 444, S = 477 on the public test set. This script does not time your
run. Use `time python mmnn_b.py ...` for that, and leave a margin.
"""

import ast
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forward_pass import count_nonzero, predict

EXAMPLE_PUBLIC = (33, 444)


def check(out: Path, problems: list, notes: list):
    """Validate my_params.txt and the weight files. Return (arch, W), or (None, None)."""
    mp = out / "my_params.txt"
    if not mp.exists():
        problems.append("my_params.txt is missing (it is needed to rebuild your network)")
        return None, None
    rows = [ln.strip() for ln in mp.read_text().splitlines()]
    while rows and not rows[-1]:
        rows.pop()
    if len(rows) != 11:
        notes.append(f"my_params.txt has {len(rows)} lines, expected 11 (only lines 3 and 6 "
                     f"are used to rebuild your network, the others document your run)")
    if len(rows) < 6:
        problems.append("my_params.txt has no line 6 (the hidden activation)")
        return None, None
    try:
        arch = [int(u) for u in ast.literal_eval(rows[2])]
    except (ValueError, SyntaxError, TypeError):
        problems.append(f"my_params.txt line 3 is not an architecture list: {rows[2]!r}")
        return None, None
    if len(arch) < 2 or arch[0] != 10 or arch[-1] != 1:
        problems.append(f"line 3 {arch} must start with 10 (the features) and end with 1")
    try:
        act = int(float(rows[5]))
    except ValueError:
        act = None
    if act != 1:
        problems.append(f"my_params.txt line 6 must be 1 (tanh), got {rows[5]!r}")

    W = []
    for l in range(1, len(arch)):
        f = out / f"w_{l}.npy"
        want = (arch[l - 1] + 1, arch[l])
        if not f.exists():
            problems.append(f"{f.name} is missing")
            continue
        w = np.load(f)
        if w.shape != want:
            problems.append(f"{f.name} has shape {w.shape}, expected {want} (row 0 is the bias)")
            continue
        if not np.all(np.isfinite(w)):
            problems.append(f"{f.name} contains NaN or inf")
            continue
        W.append(w.astype(np.float64))
    extra = sorted(p.name for p in out.glob("w_*.npy")
                   if p.stem[2:].isdigit() and int(p.stem[2:]) >= len(arch))
    if extra:
        notes.append(f"extra weight files beyond the {len(arch) - 1} layers of line 3 are "
                     f"ignored: {', '.join(extra)}")
    return (arch, W) if len(W) == len(arch) - 1 else (None, None)


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    out, data = Path(argv[1]), Path(argv[2])
    problems, notes = [], []
    arch, W = check(out, problems, notes)
    if W is not None:
        with np.load(data / "public_test.npz") as f:
            X, y = f["x"], f["y"]
        if X.shape[1] != arch[0]:
            problems.append(f"the data has {X.shape[1]} features, line 3 starts with {arch[0]}")
        else:
            pred = predict(W, X)
            M, K = int(np.sum(pred != y)), count_nonzero(W)
            total = int(sum(w.size for w in W))
            print(f"architecture {arch}, tanh hidden units")
            print(f"M (misclassified, public test) = {M}   (accuracy {1 - M / len(y):.4f})")
            print(f"K (non-zero weights)           = {K} of {total} ({K / total:.1%})")
            print(f"S = M + K                      = {M + K}   (lower is better, the part (a) "
                  f"example scores {sum(EXAMPLE_PUBLIC)})")
            for l, w in enumerate(W, 1):
                dead_in = int(np.all(w[1:] == 0, axis=1).sum())
                print(f"  w_{l}: {np.count_nonzero(w)}/{w.size} non-zero, "
                      f"{dead_in} of {w.shape[0] - 1} inputs of this layer unused")
    if notes:
        print("\nNotes (these do not change the score):")
        for n in notes:
            print(f"  {n}")
    if problems:
        print("\nProblems (any of these scores zero in grading):")
        for p in problems:
            print(f"  {p}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
