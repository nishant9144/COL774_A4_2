"""Compare your weight files against the reference weights (part (a)).

    python check_weights.py <your_output_dir> <reference_dir>

`your_output_dir` holds your w_1.npy, w_2.npy, ... one per layer (and,
optionally, your trace.txt).
`reference_dir` is a checkpoint directory from the checker archive, for
example checker_weights/part_a_tanh/final. You may also point it at a
configuration directory (checker_weights/part_a_tanh), and the `final`
checkpoint is then used.

Reports, per layer (smaller is better, and the accepted ranges are announced
separately):
  norm MSE   sum (w - w*)^2 / sum (w*)^2
  norm MAE   sum |w - w*| / sum |w*|
  max rel    max |w - w*| / |w*| over the entries with |w*| >= 1e-4
  zero mism  number of entries that are exactly 0 in one of the two arrays
             and not in the other (catches a wrong shrink, freeze or cascade)
plus the fraction of exact zeros in your layer and in the reference.

If the reference checkpoint is `final` and both directories contain a
trace.txt, the two traces are also compared. The trace is not graded, so the
comparison is only a debugging aid.
"""

import re
import sys
from pathlib import Path

import numpy as np

SIGNIFICANT = 1e-4

CHECKPOINTS = {
    "init": "straight after initialisation, before any update",
    "iter1": "after 1 iteration (one mini-batch update)",
    "iter2": "after 2 iterations",
    "epoch1": "after 1 full epoch (after freezing and cascade if E_w = 1)",
    "shrink1": "after the first iteration of epoch E_w (the first one with the shrink)",
    "freeze1": "at the end of epoch E_w, after the first freezing and cascade",
    "final": "after the last epoch",
}


def compare(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    d = np.abs(a - b)
    sq = (b ** 2).sum()
    ab = np.abs(b).sum()
    nmse = (d ** 2).sum() / sq if sq > 0 else float((d ** 2).sum())
    nmae = d.sum() / ab if ab > 0 else float(d.sum())
    big = np.abs(b) >= SIGNIFICANT
    rel = float((d[big] / np.abs(b[big])).max()) if big.any() else 0.0
    zmis = int(np.sum((a == 0) != (b == 0)))
    return {"nmse": float(nmse), "nmae": float(nmae), "rel_max": rel, "zmis": zmis,
            "zero_mine": float(np.mean(a == 0)), "zero_ref": float(np.mean(b == 0))}


def layer_of(name, prefix):
    m = re.fullmatch(prefix + r"_(\d+)\.npy", name)
    return int(m.group(1)) if m else None


def compare_traces(mine: Path, ref: Path) -> str:
    def read(p):
        rows = []
        for line in p.read_text().split("\n"):
            if line.strip():
                rows.append(line.split())
        return rows
    try:
        a, b = read(mine), read(ref)
    except Exception as exc:
        return f"could not read the traces: {exc}"
    bad = [i for i, r in enumerate(a) if len(r) != 5 or not all(x.lstrip("-").isdigit() for x in r)]
    if bad:
        return f"your trace.txt line {bad[0] + 1} is not five integers: {' '.join(a[bad[0]])!r}"
    if len(a) != len(b):
        return f"your trace.txt has {len(a)} lines, the reference has {len(b)} (one per epoch)"
    names = ["epoch", "num_sv", "num_touched", "num_frozen", "stop"]
    for i, (ra, rb) in enumerate(zip(a, b)):
        if ra != rb:
            diff = ", ".join(f"{n} {x} vs {y}" for n, x, y in zip(names, ra, rb) if x != y)
            return f"first difference at line {i + 1} (yours vs reference): {diff}"
    return f"identical ({len(a)} epochs)"


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2

    mine, ref = Path(argv[1]), Path(argv[2])
    for d in (mine, ref):
        if not d.is_dir():
            print(f"ERROR: no such directory: {d}")
            return 2

    if not any(ref.glob("ac_w_*.npy")):
        subs = [c for c in CHECKPOINTS if (ref / c).is_dir()]
        if not subs:
            print(f"ERROR: {ref} has no ac_w_*.npy and no checkpoint subdirectory")
            return 2
        pick = "final" if "final" in subs else subs[-1]
        print(f"Checkpoints here: {', '.join(subs)}. Using {pick}.")
        ref = ref / pick

    refs = sorted((f for f in ref.iterdir() if layer_of(f.name, "ac_w")),
                  key=lambda f: layer_of(f.name, "ac_w"))

    print(f"{mine}  vs  {ref}")
    if ref.name in CHECKPOINTS:
        print(f"Checkpoint {ref.name}: weights {CHECKPOINTS[ref.name]}.")
        print("A full run of param.txt reproduces this." if ref.name == "final" else
              "Dump your weights at exactly this point. A full run will not match.")
    print()

    problems = []
    strays = [f.name for f in mine.iterdir() if f.is_file() and f.suffix == ".npy"
              and layer_of(f.name, "w") is None]
    if strays:
        problems.append(f"not named w_<l>.npy: {', '.join(sorted(strays))}")

    print(f"{'layer':<7}{'norm MSE':>11}{'norm MAE':>11}{'max rel':>11}{'zero mism':>11}"
          f"{'zeros yours':>13}{'zeros ref':>11}")
    print("-" * 75)
    for rf in refs:
        layer = layer_of(rf.name, "ac_w")
        mf = mine / f"w_{layer}.npy"
        if not mf.exists():
            print(f"w_{layer:<5}{'file missing':>11}")
            problems.append(f"w_{layer}.npy is missing")
            continue
        try:
            a = np.load(mf)
        except Exception as exc:
            print(f"w_{layer:<5}{'unreadable':>11}")
            problems.append(f"w_{layer}.npy will not load: {exc}")
            continue
        b = np.load(rf)
        if a.shape != b.shape:
            print(f"w_{layer:<5}{'wrong shape':>11}   yours {a.shape}, expected {b.shape}")
            note = " (transposed?)" if a.shape == b.shape[::-1] else ""
            problems.append(f"w_{layer}.npy is {a.shape}, expected {b.shape}{note}. "
                            f"Row 0 is the bias, so the shape is (fan_in + 1, fan_out)")
            continue
        bad = int((~np.isfinite(a)).sum())
        if bad:
            print(f"w_{layer:<5}{'not finite':>11}   {bad} NaN or inf")
            problems.append(f"w_{layer}.npy has {bad} NaN or inf entries")
            continue
        if a.dtype != np.float32:
            problems.append(f"w_{layer}.npy is {a.dtype}, but the weights must be kept in float32")
        m = compare(a, b)
        print(f"w_{layer:<5}{m['nmse']:>11.2e}{m['nmae']:>11.2e}{m['rel_max']:>11.2e}"
              f"{m['zmis']:>11d}{m['zero_mine']:>12.1%}{m['zero_ref']:>11.1%}")

    extra = sorted(n for n in (layer_of(f.name, "w") for f in mine.iterdir())
                   if n and n > len(refs))
    for n in extra:
        problems.append(f"w_{n}.npy is beyond the {len(refs)} layers of this network")

    if ref.name == "final" and (ref.parent / "trace.txt").exists():
        if (mine / "trace.txt").exists():
            print(f"\ntrace.txt (not graded): {compare_traces(mine / 'trace.txt', ref.parent / 'trace.txt')}")
        else:
            problems.append("no trace.txt in your output directory (required, though not graded)")

    if problems:
        print("\nProblems:")
        for p in problems:
            print(f"  {p}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
