"""Collect the part (b) search for the report from the run logs in
report/results/b/logs, and describe the final network.

    python tools/report_b_collect.py <synthetic_binary dir> <dir with the final w_*.npy>

Writes report/results/b/search.json (one point per restart or run: M, K, S)
and report/results/b/final_network.json.
"""

import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "report", "results", "b")

# earlier search (docs/part_b_experiments.md, sections 2-4): runs with known M and K
EARLIER = [
    ("dense [10,64,32,1], no shrink, epoch 8", 32, 2817),
    ("part (a) example_long_run", 33, 444),
    ("[10,32,32,1] after the constraint phase", 25, 302),
    ("[10,32,32,1] + greedy pruning", 23, 148),
    ("[10,32,16,1] + pruning", 38, 107),
    ("[10,24,24,1] + pruning", 41, 107),
    ("[10,32,32,16,1] + pruning", 22, 131),
    ("[10,32,4,16,1] + pruning", 217, 75),
]

EVAL = re.compile(r"^(\w+)\s+ep\s+(\d+)\s+M\s+([\d.]+)\s+K\s+(\d+)\s+S\s+([\d.]+)")


def restarts(path):
    """Per restart of an exp_b log: every evaluation (stage, epoch, M, K, S)."""
    out = []
    for line in open(path):
        if line.startswith("--- restart"):
            out.append([])
        m = EVAL.match(line)
        if m and out:
            st, ep, M, K, S = m.groups()
            out[-1].append((st, int(ep), float(M), int(K), float(S)))
    return out


def search_points():
    pts = [{"group": "earlier search", "label": lab, "M": M, "K": K, "S": M + K} for lab, M, K in EARLIER]
    groups = {"sweep_cfg0": "baseline", "e2e1_old": "baseline", "e2e2_old": "baseline",
              "e2e2_final": "baseline", "sweep_cfg1": "warm-up 16", "sweep_cfg2": "warm-up 16, smaller lambda_head",
              "sweep_cfg4": "warm-up 16, smaller lambda_head", "sweep_cfg3": "smaller lambda_head",
              "e2e1_unitpass": "unit pass"}
    for path in sorted(glob.glob(os.path.join(RES, "logs", "*.txt"))):
        name = os.path.basename(path)[:-4]
        key = next((k for k in groups if name.startswith(k)), None)
        if key is None:
            continue
        for r, evals in enumerate(restarts(path)):
            done = [e for e in evals if e[0] in ("prune", "finetune", "unit")]
            if done:
                st, ep, M, K, S = min(done, key=lambda e: e[4])
                pts.append({"group": groups[key], "label": f"{name} restart {r}", "M": M, "K": K, "S": S})
    single = re.compile(r"final: M_val (\d+) K (\d+)")
    unit = re.compile(r"after unit pass .*?: S (\d+) M (\d+) K (\d+)")
    for path in sorted(glob.glob(os.path.join(RES, "logs", "seed_*.txt"))):
        name = os.path.basename(path)[:-4]
        m = single.search(open(path).read())
        grp = "baseline" if "baseline" in name else "stronger layer-1 lambda"
        pts.append({"group": grp, "label": name, "M": float(m[1]), "K": int(m[2]),
                    "S": float(m[1]) + int(m[2])})
    for path in sorted(glob.glob(os.path.join(RES, "logs", "unitpass_*.txt"))):
        m = unit.search(open(path).read())
        pts.append({"group": "unit pass", "label": os.path.basename(path)[:-4], "M": float(m[2]),
                    "K": int(m[3]), "S": float(m[1])})
    return pts


def final_network(data_dir, wdir):
    W = [np.load(os.path.join(wdir, f"w_{l}.npy")).astype(np.float64) for l in (1, 2, 3)]
    W1, W2, W3 = W
    units1 = [j for j in range(W1.shape[1]) if np.any(W1[:, j] != 0)]
    binarisers = []
    for j in units1:
        rows = np.flatnonzero(W1[1:, j])
        binarisers.append({"unit": j, "features": rows.tolist(), "weights": W1[1 + rows, j].tolist(),
                           "bias": float(W1[0, j])})
    units2 = [k for k in range(W2.shape[1]) if np.any(W2[:, k] != 0)]
    # orientation of the binarisers: the sign pattern of the first threshold unit
    ref = np.sign(W2[1 + np.array(units1), units2[0]])
    thresholds = []
    for k in units2:
        v = W2[1 + np.array(units1), k]
        same = np.all(np.sign(v) == ref)
        u = float(np.mean(np.abs(v)))
        t = -W2[0, k] / u if same else W2[0, k] / u
        thresholds.append({"unit": k, "n_inputs": int(np.count_nonzero(W2[1:, k])),
                           "mean_abs_weight": u, "rel_spread": float(np.std(np.abs(v)) / u),
                           "threshold_on_s": float(t), "head_weight": float(W3[1 + k, 0])})
    thresholds.sort(key=lambda d: d["threshold_on_s"])
    with np.load(os.path.join(data_dir, "public_test.npz")) as f:
        X, y = f["x"].astype(np.float64), f["y"].astype(np.float64)
    A = X
    for w in W[:-1]:
        A = np.tanh(A @ w[1:] + w[0])
    pred = np.where(A @ W3[1:, 0] + W3[0, 0] >= 0, 1, -1)
    # s = number of binarisers at +1 minus number at -1, in the orientation `ref`
    s = sum(ref[i] * np.sign(b["weights"][0] * X[:, b["features"][0]]) for i, b in enumerate(binarisers))
    by_s = {int(v): {"points": int(np.sum(s == v)), "errors": int(np.sum((s == v) & (pred != y))),
                     "label": int(np.sign(np.mean(y[s == v])))}  # the label depends only on s
            for v in range(-10, 11, 2)}
    return {"K": int(sum(np.count_nonzero(w) for w in W)), "nonzero_per_layer": [int(np.count_nonzero(w)) for w in W],
            "live_units": [len(units1), len(units2)], "binarisers": binarisers, "threshold_units": thresholds,
            "head_bias": float(W3[0, 0]), "public_test": {"M": int(np.sum(pred != y)), "by_s": by_s}}


def main(data_dir, wdir):
    with open(os.path.join(RES, "search.json"), "w") as f:
        json.dump(search_points(), f, indent=1)
    traj = [dict(zip(("stage", "epoch", "M", "K", "S"), e))
            for e in restarts(os.path.join(RES, "logs", "sweep_cfg0.txt"))[0]]
    with open(os.path.join(RES, "trajectory.json"), "w") as f:
        json.dump(traj, f, indent=1)
    with open(os.path.join(RES, "final_network.json"), "w") as f:
        json.dump(final_network(data_dir, wdir), f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
