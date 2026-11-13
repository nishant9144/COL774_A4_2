"""Build report/report.pdf: fill the tables of report/report.template.html from
report/results/*, write report/report.html and print it with headless Chrome.

    python report/build_report.py [path to chrome]

Run report/make_figures.py first. Every number in a table comes from the
result files; numbers quoted in the text were checked against them by hand.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def load(path):
    with open(os.path.join(RES, path)) as f:
        return json.load(f)


def table(head, rows, cls=""):
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def pct(x, d=2):
    return f"{100 * x:.{d}f}"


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
    return table(["epoch", "<i>H</i>", "<i>J</i>", "public acc. %", "|<i>S<sub>e</sub></i>|",
                  "|<i>T<sub>e</sub></i>|", "head non-zero", "frozen % W1 / W2 / W3", "<i>K</i>", "stop"],
                 rows, "num")


def t_a_logistic():
    spec = [("svm_base", "SVM head (hinge)", "yes", 50), ("svm_plain", "SVM head (hinge)", "no", 50),
            ("log_plain", "sigmoid + logistic", "no", 50), ("log_plain", "sigmoid + logistic", "no", 120),
            ("log_shrink", "sigmoid + logistic", "yes", 50)]
    rows = []
    for name, loss, shrink, ep in spec:
        r = load(f"a/{name}.json")["epochs"][ep - 1]
        rows.append([loss, shrink, ep, pct(r["val_acc"], 3), *r["nonzero"], f"{sum(r['nonzero']):,}"])
    return table(["output unit and loss", "shrink + freezing", "epochs", "public acc. %",
                  "non-zero W1 (704)", "W2 (2080)", "W3 (33)", "total (2817)"], rows, "num")


SWEEP_ROWS = [("&lambda;<sub>head</sub>", ["lh_0", "lh_0.0005", "lh_0.001", "svm_base", "lh_0.004", "lh_0.008",
                                          "lh_0.016"], ["0", "0.0005", "0.001", "0.002", "0.004", "0.008", "0.016"]),
              ("&lambda;<sub>hidden</sub>", ["lhid_0", "lhid_3e-05", "svm_base", "lhid_0.0003", "lhid_0.001"],
               ["0", "0.00003", "0.0001", "0.0003", "0.001"]),
              ("<i>E<sub>w</sub></i>", ["ew_1", "ew_5", "ew_10", "svm_base", "ew_25", "ew_40", "svm_plain"],
               ["1", "5", "10", "15", "25", "40", "&gt; 50 (none)"])]


def t_a_sweeps():
    rows = []
    for label, names, vals in SWEEP_ROWS:
        for i, (n, v) in enumerate(zip(names, vals)):
            d = load(f"a/{n}.json")
            r = d["epochs"][-1]
            first = label if i == 0 else ""
            v = f"<b>{v}</b>" if n == "svm_base" else v
            rows.append([first, v, " / ".join(map(str, r["nonzero"])), sum(r["nonzero"]), r["head_nonzero"],
                         pct(r["val_acc"], 3), d["stop_epoch"] or "&ndash;"])
    return table(["setting changed", "value", "non-zero W1 / W2 / W3", "<i>K</i>", "head non-zero",
                  "public acc. %", "stop epoch"], rows, "num sweep")


def t_a_stop():
    rows = []
    for name, label in (("svm_base", "example (seed 42)"), ("seed_1", "seed 1"), ("seed_2", "seed 2")):
        d = load(f"a/{name}.json")
        s, r = d["stop_epoch"], d["epochs"]
        a, f = r[s - 1], r[-1]
        rows.append([label, s, pct(a["val_acc"]), pct(f["val_acc"]), sum(a["nonzero"]), sum(f["nonzero"])])
    return table(["run", "stop fires at epoch", "acc. at stop %", "acc. at epoch 50 %", "<i>K</i> at stop",
                  "<i>K</i> at epoch 50"], rows, "num")


# ----------------------------------------------------------------------------
# part (b)

def t_b_heldout():
    rows = [[r["data"], r["selection_S"], r["M"], r["K"], f"<b>{r['S']}</b>", r["scored_on"]]
            for r in load("b/heldout.json")["rows"]]
    return table(["data", "validation <i>S</i> of the selected network", "<i>M</i>", "<i>K</i>", "<i>S</i>",
                  "scored on"], rows, "num")


def t_b_network():
    net = load("b/final_network.json")
    rows = [[f"{t['threshold_on_s']:+.2f}", t["n_inputs"], f"{t['mean_abs_weight']:.2f}",
             f"{100 * t['rel_spread']:.1f}", f"{t['head_weight']:+.2f}"] for t in net["threshold_units"]]
    return table(["threshold on <i>s</i>", "inputs", "mean |weight|", "spread of |weight| %", "head weight"],
                 rows, "num")


def t_b_binarisers():
    net = load("b/final_network.json")
    bs = sorted(net["binarisers"], key=lambda b: b["features"][0])
    head = ["feature"] + [str(b["features"][0] + 1) for b in bs]
    row = ["weight"] + [f"{b['weights'][0]:+.2f}" for b in bs]
    return table(head, [row], "num")


# ----------------------------------------------------------------------------
# part (c)

# the Kaggle runs of part (c): progress.json of each run, copied to results/c/
C_RUNS = [("prune2_progress.json", "1. magnitude pruning, 2 epochs per stage"),
          ("shrink5e-4_progress.json", "2. shrink, &lambda;<sub>hidden</sub> = 5&middot;10<sup>&minus;4</sup>"),
          ("shrink5e-3_progress.json", "3. shrink, &lambda;<sub>hidden</sub> = 5&middot;10<sup>&minus;3</sup> (final)"),
          ("prune5_progress.json", "4. magnitude pruning, 5 epochs per stage")]
C_FINAL = "shrink5e-3_progress.json"


def c_runs():
    return [(name, label, load(f"c/{name}")) for name, label in C_RUNS
            if os.path.exists(os.path.join(RES, "c", name))]


def t_c_runs():
    rows = []
    for _, label, d in c_runs():
        hist, best = d["history"], d["best"]
        rows.append([label, len(hist) - 1, f"{best['K']:,}", pct(best["acc"]), best["stage"],
                     f"{hist[-1]['hours']:.2f}"])
    return table(["run", "epochs", "<i>K</i> of the saved model", "its public acc. %", "saved at",
                  "hours on the T4"], rows, "num left")


def t_c_progress():
    rows = [[h["stage"].replace("hinge.", "epoch "), f"{h['K']:,}", pct(h["K"] / 24373088, 2),
             pct(h["public_acc"]), f"{h['hours']:.2f}"] for h in load(f"c/{C_FINAL}")["history"]]
    return table(["checkpoint", "<i>K</i>", "non-zero %", "public acc. %", "hours"], rows, "num")


def c_prune5():
    if not os.path.exists(os.path.join(RES, "c", "prune5_progress.json")):
        return '<span class="todo">Result pending.</span>'
    d = load("c/prune5_progress.json")
    best, last = d["best"], d["history"][-1]
    stage = best["stage"].split(".")[0]
    where = ("the final fine-tuning" if stage == "finetune"
             else f"stage {stage[len('stage'):]} of {d['cfg']['stages']}")
    return (f"Kept model: <i>K</i> = {best['K']:,} at {pct(best['acc'])}&nbsp;% after {where} "
            f"({last['hours']:.2f}&nbsp;h for the whole run). At the end of the run (<i>K</i> = {last['K']:,}) "
            f"the accuracy was {pct(last['public_acc'])}&nbsp;%.")


def t_c_blocks():
    path = os.path.join(RES, "c", "blocks.json")
    if not os.path.exists(path):
        return ""
    rows = [[name, f"{b['nonzero']:,}", f"{b['weights']:,}", f"{100 * b['nonzero'] / b['weights']:.2f}",
             f"{b['zero_channels']} / {b['channels']}" if b["channels"] else "&ndash;"]
            for name, b in load("c/blocks.json").items()]
    return ('<p class="tcap"><b>Table 12.</b> The final model per block (blocks as in <code>check_part_c.py</code>): '
            'non-zero weights, and conv output channels whose filters are entirely zero.</p>'
            + table(["block", "non-zero", "weights", "non-zero %", "zero channels / channels"], rows, "num left"))


def fig_c():
    return ('<figure><img src="figures/c_search.svg"><figcaption><b>Figure 7.</b> The search: public-test '
            'accuracy against the number of non-zero weights, one point per evaluated epoch of every Kaggle '
            'run, from the dense model (left) towards fewer weights. The pruning runs move right stage by stage; '
            'the shrink runs move right fastest in the first epochs, when the learning rate and with it the shrink '
            'are largest. The collapses of runs 1 and 4 (stages 22 and 23) are below the axis.</figcaption></figure>')


FILL = {"T_A_EPOCHS": t_a_epochs, "T_A_LOGISTIC": t_a_logistic, "T_A_SWEEPS": t_a_sweeps,
        "T_A_STOP": t_a_stop, "T_B_HELDOUT": t_b_heldout, "T_B_NETWORK": t_b_network,
        "T_B_BINARISERS": t_b_binarisers, "T_C_RUNS": t_c_runs, "T_C_PROGRESS": t_c_progress,
        "T_C_BLOCKS": t_c_blocks, "FIG_C": fig_c, "C_PRUNE5": c_prune5,
        "C_HOURS": lambda: f"{sum(d['history'][-1]['hours'] for _, _, d in c_runs()):.1f}"}


def main(chrome="google-chrome"):
    with open(os.path.join(HERE, "report.template.html")) as f:
        doc = f.read()
    for key, fn in FILL.items():
        doc = doc.replace("{{" + key + "}}", fn())
    assert "{{" not in doc, "unfilled placeholder"
    out_html = os.path.join(HERE, "report.html")
    with open(out_html, "w") as f:
        f.write(doc)
    profile = tempfile.mkdtemp()  # throwaway browser profile
    try:
        subprocess.run([shutil.which(chrome) or chrome, "--headless=new", "--disable-gpu", "--no-first-run",
                        "--no-default-browser-check", f"--user-data-dir={profile}", "--no-pdf-header-footer",
                        f"--print-to-pdf={os.path.join(HERE, 'report.pdf')}", "file://" + out_html],
                       check=True, capture_output=True, timeout=120)
    finally:
        shutil.rmtree(profile, ignore_errors=True)
    print("wrote", os.path.join(HERE, "report.pdf"))


if __name__ == "__main__":
    main(*sys.argv[1:2])
