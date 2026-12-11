"""Build report/report.pdf from report/report.tex.

    python report/build_report.py

Writes the data tables and the numbers computed from the results to
report/generated/*.tex (read by report.tex with \\input), then compiles
report.tex with Tectonic (conda-forge package `tectonic`). Run
report/make_figures.py first. Every number in a table comes from the result
files; numbers quoted in the text were checked against them by hand.
"""

import json
import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
RES, GEN = os.path.join(HERE, "results"), os.path.join(HERE, "generated")


def load(path):
    with open(os.path.join(RES, path)) as f:
        return json.load(f)


def table(cols, head, rows):
    """A booktabs tabular; a row equal to MIDRULE draws a rule between groups."""
    lines = [rf"\begin{{tabular}}{{{cols}}}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    lines += [r"\midrule" if r is MIDRULE else " & ".join(map(str, r)) + r" \\" for r in rows]
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


MIDRULE = object()


def pct(x, d=2):
    return f"{100 * x:.{d}f}"


def mathnum(n):
    return f"{n:,}".replace(",", "{,}")  # no space after the comma in math mode


def tt(name):
    return r"\texttt{" + name.replace("_", r"\_") + "}"


# ----------------------------------------------------------------------------
# part (a)

def t_a_epochs():
    d = load("a/svm_base.json")
    rows = []
    for e in (1, 3, 4, 5, 8, 14, 15, 16, 20, 30, 39, 41, 42, 50):
        r = d["epochs"][e - 1]
        frozen = " / ".join(f"{100 * z / s:.0f}" for z, s in zip(r["zeros"], d["sizes"]))
        rows.append([e, f"{r['hinge']:.4f}", f"{r['J']:.4f}", pct(r["val_acc"]), f"{r['num_sv']:,}",
                     f"{r['num_touched']:,}", r["head_nonzero"], frozen, f"{sum(r['nonzero']):,}", r["stop"]])
    return table("rrrrrrrcrr", ["epoch", "$H$", "$J$", r"public acc.\ \%", "$|S_e|$", "$|T_e|$", "head non-zero",
                                r"frozen \% $W_1$ / $W_2$ / $W_3$", "$K$", "stop"], rows)


def t_a_logistic():
    spec = [("svm_base", "SVM head (hinge)", "yes", 50), ("svm_plain", "SVM head (hinge)", "no", 50),
            ("log_plain", "sigmoid + logistic", "no", 50), ("log_plain", "sigmoid + logistic", "no", 120),
            ("log_shrink", "sigmoid + logistic", "yes", 50)]
    rows = []
    for name, loss, shrink, ep in spec:
        r = load(f"a/{name}.json")["epochs"][ep - 1]
        rows.append([loss, shrink, ep, pct(r["val_acc"], 3), *r["nonzero"], f"{sum(r['nonzero']):,}"])
    return table("lcrrrrrr", ["output unit and loss", "shrink + freezing", "epochs", r"public acc.\ \%",
                              "$W_1$ (704)", "$W_2$ (2080)", "$W_3$ (33)", "total (2817)"], rows)


SWEEP_ROWS = [(r"$\lambda_{\mathrm{head}}$", ["lh_0", "lh_0.0005", "lh_0.001", "svm_base", "lh_0.004", "lh_0.008",
                                             "lh_0.016"], ["0", "0.0005", "0.001", "0.002", "0.004", "0.008", "0.016"]),
              (r"$\lambda_{\mathrm{hidden}}$", ["lhid_0", "lhid_3e-05", "svm_base", "lhid_0.0003", "lhid_0.001"],
               ["0", "0.00003", "0.0001", "0.0003", "0.001"]),
              ("$E_w$", ["ew_1", "ew_5", "ew_10", "svm_base", "ew_25", "ew_40", "svm_plain"],
               ["1", "5", "10", "15", "25", "40", "$>50$ (none)"])]


def t_a_sweeps():
    rows = []
    for g, (label, names, vals) in enumerate(SWEEP_ROWS):
        if g:
            rows.append(MIDRULE)
        for i, (n, v) in enumerate(zip(names, vals)):
            d = load(f"a/{n}.json")
            r = d["epochs"][-1]
            cells = [label if i == 0 else "", v, " / ".join(map(str, r["nonzero"])), sum(r["nonzero"]),
                     r["head_nonzero"], pct(r["val_acc"], 3), d["stop_epoch"] or "--"]
            if n == "svm_base":
                cells[1:] = [rf"\textbf{{{c}}}" for c in cells[1:]]
            rows.append(cells)
    return table("llcrrrr", ["setting changed", "value", "non-zero $W_1$ / $W_2$ / $W_3$", "$K$", "head non-zero",
                             r"public acc.\ \%", "stop epoch"], rows)


def t_a_stop():
    rows = []
    for name, label in (("svm_base", "example (seed 42)"), ("seed_1", "seed 1"), ("seed_2", "seed 2")):
        d = load(f"a/{name}.json")
        s, r = d["stop_epoch"], d["epochs"]
        a, f = r[s - 1], r[-1]
        rows.append([label, s, pct(a["val_acc"]), pct(f["val_acc"]), sum(a["nonzero"]), sum(f["nonzero"])])
    return table("lrrrrr", ["run", "stop fires at epoch", r"acc.\ at stop \%", r"acc.\ at epoch 50 \%",
                            "$K$ at stop", "$K$ at epoch 50"], rows)


# ----------------------------------------------------------------------------
# part (b)

def t_b_heldout():
    rows = [[r["data"].replace("_", r"\_"), r["selection_S"], r["M"], r["K"], rf"\textbf{{{r['S']}}}",
             r["scored_on"]] for r in load("b/heldout.json")["rows"]]
    return table("lrrrrl", ["data", r"validation $S$", "$M$", "$K$", "$S$", "scored on"], rows)


def t_b_network():
    net = load("b/final_network.json")
    rows = [[f"${t['threshold_on_s']:+.2f}$", t["n_inputs"], f"{t['mean_abs_weight']:.2f}",
             f"{100 * t['rel_spread']:.1f}", f"${t['head_weight']:+.2f}$"] for t in net["threshold_units"]]
    return table("rrrrr", ["threshold on $s$", "inputs", r"mean $|$weight$|$", r"spread of $|$weight$|$ \%",
                           "head weight"], rows)


def t_b_binarisers():
    bs = sorted(load("b/final_network.json")["binarisers"], key=lambda b: b["features"][0])
    head = ["feature"] + [str(b["features"][0] + 1) for b in bs]
    return table("l" + "r" * len(bs), head, [["weight"] + [f"${b['weights'][0]:+.2f}$" for b in bs]])


# ----------------------------------------------------------------------------
# part (c)

# the Kaggle runs of part (c): progress.json of each run, copied to results/c/
C_RUNS = [("prune2_progress.json", "1. magnitude pruning, 2 ep/stage"),
          ("shrink5e-4_progress.json", r"2. plain shrink, $\lambda_{\mathrm{hidden}} = 5\cdot10^{-4}$"),
          ("shrink5e-3_progress.json", r"3. plain shrink, $\lambda_{\mathrm{hidden}} = 5\cdot10^{-3}$"),
          ("prune5_progress.json", "4. magnitude pruning, 5 ep/stage"),
          ("v2_progress.json", r"5. res/BN shrink + snap/KD"),
          ("v2_agg_progress.json", r"6. harsher shrink ($\lambda_{\mathrm{hidden}} = 7\cdot10^{-3}$)"),
          ("v3_progress.json", r"\textbf{7. longer snap schedule (final)}")]
C_FINAL = "v3_progress.json"


def c_runs():
    return [(name, label, load(f"c/{name}")) for name, label in C_RUNS
            if os.path.exists(os.path.join(RES, "c", name))]


def checkpoint(stage):
    """'stage18.1' -> 'stage 18.1', 'hinge.10' -> 'epoch 10', 'snap7.bn' -> 'snap 7 (BN)',
    'snap9r.3' -> 'snap 9 rescue 3'."""
    if stage == "dense":
        return "dense (fallback)"
    if stage.endswith(".bn"):
        return stage[:-3].replace("snap", "snap ") + " (BN)"
    if stage.startswith("snap") and "r." in stage:
        return stage.replace("snap", "snap ").replace("r.", " rescue ")
    return (stage.replace("hinge.", "epoch ").replace("finetune.", "fine-tune ")
            .replace("stage", "stage ").replace("snap", "snap "))


def t_c_runs():
    rows = []
    for name, label, d in c_runs():
        hist, best = d["history"], d["best"]
        n_ep = sum(1 for h in hist if h["stage"] != "dense" and not h["stage"].endswith(".bn"))
        cells = [label, n_ep, f"{best['K']:,}", pct(best["acc"]), checkpoint(best["stage"]),
                 f"{hist[-1]['hours']:.2f}"]
        if name == C_FINAL:
            cells[1:] = [rf"\textbf{{{c}}}" for c in cells[1:]]
        rows.append(cells)
    return table("lrrrlr", ["run", "epochs", "$K$ kept", r"public acc.\ \%", "saved at", "T4 hours"], rows)


def fmt_nz_pct(k, tot):
    p = 100.0 * k / tot
    if k == 0:
        return "0.000"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def t_c_progress():
    hist = {h["stage"]: h for h in load(f"c/{C_FINAL}")["history"]}
    stage1 = ["dense", "hinge.1", "hinge.3", "hinge.5", "hinge.8", "hinge.10"]
    best = load(f"c/{C_FINAL}")["best"]["stage"]
    stage2 = []
    for i in range(1, 30):
        for s in (f"snap{i}.bn", f"snap{i}r.3"):
            if s in hist and hist[s]["K"] > 0:
                stage2.append(s)
        if best.startswith(f"snap{i}.") and best not in stage2:
            stage2.insert(len(stage2) - 1, best)
    rows = []
    for s in stage1:
        h = hist[s]
        lbl = "dense" if s == "dense" else checkpoint(s)
        rows.append([lbl, f"{h['K']:,}", fmt_nz_pct(h["K"], 24373088), pct(h["public_acc"]),
                     f"{h['hours']:.2f}"])
    rows.append(MIDRULE)
    for s in stage2:
        h = hist[s]
        rows.append([checkpoint(s), f"{h['K']:,}", fmt_nz_pct(h["K"], 24373088), pct(h["public_acc"]),
                     f"{h['hours']:.2f}"])
    return table("lrrrr", ["checkpoint", "$K$", r"non-zero \%", r"public acc.\ \%", "hours"], rows)


def t_c_blocks():
    rows = [[tt(name.removeprefix("features.")), f"{b['nonzero']:,}", f"{b['weights']:,}",
             fmt_nz_pct(b["nonzero"], b["weights"]),
             f"{b['zero_channels']} / {b['channels']}" if b["channels"] else "--"]
            for name, b in load("c/blocks.json").items()]
    return table("lrrrr", ["block", "non-zero", "weights", r"non-zero \%", "zero channels / channels"], rows)


def c_prune5():
    if not os.path.exists(os.path.join(RES, "c", "prune5_progress.json")):
        return r"\textbf{Result pending.}"
    d = load("c/prune5_progress.json")
    best, last = d["best"], d["history"][-1]
    stage = best["stage"].split(".")[0]
    where = ("the final fine-tuning" if stage == "finetune"
             else f"stage {stage[len('stage'):]} of {d['cfg']['stages']}")
    return (f"Kept model: $K = {mathnum(best['K'])}$ at {pct(best['acc'])}\\,\\% after {where} "
            f"({last['hours']:.2f}\\,h for the whole run). At the end of the run ($K = {mathnum(last['K'])}$) "
            f"the accuracy was {pct(last['public_acc'])}\\,\\%.")


def values():
    """Numbers used in the text, as macros."""
    hours = sum(d["history"][-1]["hours"] for _, _, d in c_runs())
    return "\n".join([rf"\newcommand{{\cPruneFive}}{{{c_prune5()}}}",
                      rf"\newcommand{{\cGpuHours}}{{{hours:.1f}}}", ""])


OUT = {"t_a_epochs": t_a_epochs, "t_a_logistic": t_a_logistic, "t_a_sweeps": t_a_sweeps, "t_a_stop": t_a_stop,
       "t_b_heldout": t_b_heldout, "t_b_network": t_b_network, "t_b_binarisers": t_b_binarisers,
       "t_c_runs": t_c_runs, "t_c_progress": t_c_progress, "t_c_blocks": t_c_blocks, "values": values}


def main():
    os.makedirs(GEN, exist_ok=True)
    for name, fn in OUT.items():
        with open(os.path.join(GEN, name + ".tex"), "w") as f:
            f.write(fn())
    tectonic = shutil.which("tectonic")
    assert tectonic, "tectonic not found: conda install -c conda-forge tectonic"
    subprocess.run([tectonic, "report.tex"], cwd=HERE, check=True)
    print("wrote", os.path.join(HERE, "report.pdf"))


if __name__ == "__main__":
    main()
