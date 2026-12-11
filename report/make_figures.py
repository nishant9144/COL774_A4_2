"""Figures of the report, from report/results/*.

    python report/make_figures.py

Writes report/figures/*.pdf (included by report.tex). Part (c) figures are made only once
report/results/c/progress.json exists (copied from the Kaggle run).
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")

# categorical slots in fixed order (validated: 4 adjacent / 3 all-pairs, light)
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#9a9993", "#e6e5e0"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "lines.linewidth": 1.6, "lines.markersize": 4.5, "legend.frameon": True,
    "legend.framealpha": 1.0, "legend.edgecolor": "none", "legend.fancybox": False,
    "pdf.fonttype": 42, "figure.dpi": 150, "axes.titlelocation": "left",
})


def load(path):
    with open(os.path.join(RES, path)) as f:
        return json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close(fig)


def mark_epochs(ax, ew, stop, label=False):
    """E_w (start of the constraint phase) and the epoch the stopping criterion fires."""
    for x, txt, ls in ((ew, "$E_w$", ":"), (stop, "stop", "--")):
        if x:
            ax.axvline(x, color=INK2, lw=0.9, ls=ls, zorder=0)
            if label:
                ax.text(x + 0.6, 0.97, txt, transform=ax.get_xaxis_transform(), va="top",
                        fontsize=7, color=INK2)


# ----------------------------------------------------------------------------
# part (a)

def fig_a_training():
    d = load("a/svm_base.json")
    rows, ew, stop = d["epochs"], d["params"]["E_w"], d["stop_epoch"]
    ep = [r["epoch"] for r in rows]
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.3), constrained_layout=True)

    ax = axs[0, 0]
    ax.plot(ep, [r["J"] for r in rows], color=BLUE, label="objective $J$ (11)")
    ax.plot(ep, [r["hinge"] for r in rows], color=ORANGE, label="hinge loss $H$")
    ax.set_yscale("log")
    ax.set_title("(a) training loss")
    ax.legend(loc="upper right")

    ax = axs[0, 1]
    ax.plot(ep, [100 * r["val_acc"] for r in rows], color=BLUE, label="public test")
    ax.plot(ep, [100 * r["train_acc"] for r in rows], color=ORANGE, label="training set")
    ax.set_ylim(99.0, 100.0)
    ax.set_title("(b) accuracy, %")
    ax.legend(loc="lower right")

    ax = axs[0, 2]
    ax.plot(ep, [r["num_sv"] for r in rows], color=BLUE, label="support vectors $|S_e|$")
    ax.plot(ep, [r["num_touched"] or np.nan for r in rows], color=ORANGE, label="touched $|T_e|$")
    N = 200000  # training examples
    ax.axhline(N, color=MUTED, lw=0.8)
    ax.text(len(ep), N * 1.15, "$N$", color=INK2, fontsize=7, ha="right")
    ax.set_yscale("log")
    ax.set_ylim(150, 2e6)
    ax.set_title("(c) $|S_e|$ and $|T_e|$")
    ax.legend(loc="lower right")

    ax = axs[1, 0]
    ax.plot(ep, [r["head_nonzero"] for r in rows], color=BLUE, marker="o", ms=2.5)
    ax.set_ylim(0, 34)
    ax.set_title("(d) non-zero head weights (of 32)")

    ax = axs[1, 1]
    for l, c in enumerate((BLUE, ORANGE, AQUA)):
        ax.plot(ep, [100 * r["zeros"][l] / d["sizes"][l] for r in rows], color=c,
                label=f"$W^{{({l + 1})}}$ ({d['sizes'][l]} entries)")
    ax.set_ylim(0, 100)
    ax.set_title("(e) frozen weights, % of the layer")
    ax.legend(loc="lower right")

    ax = axs[1, 2]
    ax.plot(ep, [sum(r["nonzero"]) for r in rows], color=BLUE)
    ax.set_ylim(0, 3000)
    ax.set_title("(f) non-zero weights $K$")

    for i, ax in enumerate(axs.flat):
        mark_epochs(ax, ew, stop, label=(i == 3))
        ax.set_xlim(0.5, len(ep) + 0.5)
        if i >= 3:
            ax.set_xlabel("epoch")
    save(fig, "a_training.pdf")


def fig_a_logistic():
    runs = [("svm_base", "SVM head, shrink + freezing (example)", BLUE),
            ("svm_plain", "SVM head, no shrink", ORANGE),
            ("log_plain", "logistic, no shrink", AQUA),
            ("log_shrink", "logistic, shrink + freezing", YELLOW)]
    fig, ax = plt.subplots(figsize=(7.0, 2.7), constrained_layout=True)
    for name, label, c in runs:
        rows = load(f"a/{name}.json")["epochs"]
        ax.plot([r["epoch"] for r in rows], [100 * r["val_acc"] for r in rows], color=c, label=label)
    ax.axvline(50, color=INK2, lw=0.9, ls="--", zorder=0)
    ax.text(51, 62, "end of the example's\n50 epochs", fontsize=7, color=INK2)
    ax.set_ylim(45, 101)
    ax.set_xlabel("epoch")
    ax.set_ylabel("public-test accuracy, %")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, "a_logistic.pdf")


SWEEPS = [  # (axis label, run names in order, tick labels, index of the example's value)
    ("$\\lambda_{head}$ ($\\times 10^{-3}$)",
     ["lh_0", "lh_0.0005", "lh_0.001", "svm_base", "lh_0.004", "lh_0.008", "lh_0.016"],
     ["0", "0.5", "1", "2", "4", "8", "16"], 3),
    ("$\\lambda_{hidden}$ ($\\times 10^{-3}$)", ["lhid_0", "lhid_3e-05", "svm_base", "lhid_0.0003", "lhid_0.001"],
     ["0", "0.03", "0.1", "0.3", "1"], 2),
    ("$E_w$", ["ew_1", "ew_5", "ew_10", "svm_base", "ew_25", "ew_40", "svm_plain"],
     ["1", "5", "10", "15", "25", "40", "none"], 3),
]


def fig_a_sweeps():
    """Final K and accuracy when one setting of the example is changed. Values
    outside the plotted range (the dead network of E_w = 1) sit on the axis
    edge as a triangle with their value written next to them."""
    rows_cfg = (("K", "non-zero weights $K$", (100, 4000), True),
                ("acc", "public-test accuracy, %", (98.5, 100.05), False))
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 3.5), constrained_layout=True)
    for col, (title, names, ticks, base) in enumerate(SWEEPS):
        res = [load(f"a/{n}.json")["epochs"][-1] for n in names]
        x = np.arange(len(names))
        for row, (key, ylab, (lo, hi), log) in enumerate(rows_cfg):
            vals = np.array([sum(r["nonzero"]) if key == "K" else 100 * r["val_acc"] for r in res], float)
            out = vals < lo
            shown = np.where(out, np.nan, vals)
            ax = axs[row, col]
            ax.plot(x, shown, color=BLUE, marker="o")
            ax.plot(x[base], vals[base], marker="o", ms=7, mfc="white", mec=BLUE, mew=1.6, ls="none")
            for i in np.flatnonzero(out):
                ax.plot(x[i], lo, marker="v", color=BLUE, clip_on=False)
                ax.text(x[i] + 0.25, lo, f"{vals[i]:.3g}", fontsize=6.5, color=INK2, va="bottom")
            ax.set_xticks(x, ticks)
            if log:
                ax.set_yscale("log")
            ax.set_ylim(lo, hi)
            if row == 0:
                ax.set_title(f"varying {title.split(' (')[0]}")
            else:
                ax.set_xlabel(title)
            if col == 0:
                ax.set_ylabel(ylab)
    save(fig, "a_sweeps.pdf")


# ----------------------------------------------------------------------------
# part (b)

def fig_b_search():
    pts = [p for p in load("b/search.json") if p["K"] > 0]
    groups = [("baseline", "final recipe (restarts)", BLUE, "o"),
              ("variants", "variants: warm-up, $\\lambda$", ORANGE, "s"),
              ("unit pass", "with the unit pass", AQUA, "^"),
              ("earlier search", "earlier search", MUTED, "D")]
    variant = {"warm-up 16", "warm-up 16, smaller lambda_head", "smaller lambda_head", "stronger layer-1 lambda"}
    fig, ax = plt.subplots(figsize=(7.0, 3.4), constrained_layout=True)
    for S in (150, 200, 300, 500, 1000, 3000):
        K = np.geomspace(60, 3000, 200)
        M = S - K
        ok = M > 8
        ax.plot(K[ok], M[ok], color=GRID, lw=0.9, zorder=0)
        ax.text(K[ok][-1] * 0.98, M[ok][-1], f"S={S}", fontsize=6.5, color=MUTED, ha="right", va="bottom")
    for key, label, c, mk in groups:
        sel = [p for p in pts if (p["group"] in variant if key == "variants" else p["group"] == key)]
        ax.scatter([p["K"] for p in sel], [p["M"] for p in sel], s=16, color=c, marker=mk, label=label,
                   edgecolors="white", linewidths=0.6, zorder=3)
    ax.scatter([107], [32], s=110, marker="*", color=INK, edgecolors="white", linewidths=0.6, zorder=4,
               label="submitted (released data)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(60, 3000)
    ax.set_ylim(8, 600)
    ax.set_xlabel("non-zero weights $K$")
    ax.set_ylabel("validation mistakes $M$")
    ax.legend(loc="upper right")
    save(fig, "b_search.pdf")


def fig_b_trajectory():
    traj = load("b/trajectory.json")
    ep = np.arange(len(traj))
    fig, ax = plt.subplots(figsize=(7.0, 2.6), constrained_layout=True)
    for key, c, label in (("K", BLUE, "non-zero weights $K$"), ("M", ORANGE, "validation mistakes $M$"),
                          ("S", AQUA, "$S = M + K$")):
        ax.plot(ep, [t[key] for t in traj], color=c, marker="o", ms=2.5, label=label)
    stages = [t["stage"] for t in traj]
    for i, st in enumerate(stages):
        if st == "prune":
            ax.axvline(i, color=INK2, lw=0.8, ls=":", zorder=0)
    first = {st: stages.index(st) for st in ("warmup", "sparse", "prune")}
    for st, txt in (("warmup", "warm-up"), ("sparse", "constraint phase"), ("prune", "prune / fine-tune")):
        ax.text(first[st] + 0.3, 1.03, txt, transform=ax.get_xaxis_transform(), fontsize=7, color=INK2)
    ax.set_yscale("log")
    ax.set_xticks(ep[::3], [str(traj[i]["epoch"]) for i in ep[::3]])
    ax.set_xlabel("evaluation (labelled with the epoch count); dotted lines: greedy pruning")
    ax.legend(loc="upper right")
    save(fig, "b_trajectory.pdf")


def fig_b_network():
    net = load("b/final_network.json")
    by_s = net["public_test"]["by_s"]
    s = np.array(sorted(int(k) for k in by_s))
    pts = np.array([by_s[str(v)]["points"] for v in s])
    err = np.array([by_s[str(v)]["errors"] for v in s])
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), constrained_layout=True,
                            gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    label = {v: by_s[str(v)]["label"] for v in s}
    pred = {v: label[v] * (-1 if by_s[str(v)]["errors"] > by_s[str(v)]["points"] / 2 else 1) for v in s}
    for row, (y0, vals) in enumerate(((1.15, label), (0.0, pred))):
        for v in s:
            ax.add_patch(plt.Rectangle((v - 0.9, y0), 1.8, 0.85, color=BLUE if vals[v] > 0 else ORANGE,
                                       lw=0))
            ax.text(v, y0 + 0.42, "+" if vals[v] > 0 else "−", ha="center", va="center",
                    color="white", fontsize=8, fontweight="bold")
    for t in net["threshold_units"]:
        ax.plot([t["threshold_on_s"]] * 2, [-0.25, 0.0], color=INK, lw=1.2)
    for v in (-9, 9):
        ax.plot([v, v], [-0.25, 0.0], color=INK2, lw=1.0, ls=(0, (2, 1.5)))
    ax.text(0, -0.55, "solid ticks: the 8 learned thresholds; dashed: the 2 missing ones (s = ±9)",
            ha="center", va="center", fontsize=6.5, color=INK2)
    ax.set_yticks([0.42, 1.57], ["network", "label"])
    ax.set_xticks(range(-10, 11, 2))
    ax.set_xlim(-11, 11)
    ax.set_ylim(-0.8, 2.1)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("(a) label and prediction for each value of s")
    ax.set_xlabel("s = signed sum of the 10 binariser outputs")
    ax = axs[1]
    ax.bar(s, pts, width=1.4, color=MUTED, label="test points")
    ax.bar(s, err, width=1.4, color=ORANGE, label="misclassified")
    ax.set_yscale("log")
    ax.set_xticks(range(-10, 11, 2))
    ax.set_title("(b) public test points and mistakes per value of s")
    ax.set_xlabel("s")
    ax.legend(loc="upper left")
    save(fig, "b_network.pdf")


# ----------------------------------------------------------------------------
# part (c)

C_RUNS = [("prune2_progress.json", "1. pruning, 2 ep/stage", MUTED, "-"),
          ("shrink5e-4_progress.json", r"2. plain shrink, $\lambda_{hid}=5\cdot10^{-4}$", YELLOW, "-"),
          ("shrink5e-3_progress.json", r"3. plain shrink, $\lambda_{hid}=5\cdot10^{-3}$", ORANGE, "-"),
          ("prune5_progress.json", "4. pruning, 5 ep/stage", AQUA, "-"),
          ("v2_progress.json", "5. res/BN shrink + cascade + snap/KD", BLUE, "--"),
          ("v2_agg_progress.json", r"6. harsher shrink ($\lambda_{hid}=7\cdot10^{-3}$)", INK2, "--"),
          ("v3_progress.json", "7. longer snap schedule (final)", BLUE, "-")]


def fig_c_search():
    fig, ax = plt.subplots(figsize=(7.0, 3.6), constrained_layout=True)
    for name, label, color, ls in C_RUNS:
        if not os.path.exists(os.path.join(RES, "c", name)):
            continue
        hist = [h for h in load(f"c/{name}")["history"] if h["K"] > 0]
        ax.plot([h["K"] for h in hist], [100 * h["public_acc"] for h in hist], color=color, ls=ls,
                marker="o", ms=2.4, lw=1.15, label=label)
    ax.set_ylim(91.5, 99.3)  # collapses and early harsh-shrink dips below 91.5 % are off-axis
    ax.axhline(97.0, color=INK2, lw=0.9, ls="--", zorder=1.8, label="gate, 97 %")
    ax.axhline(97.5, color=INK2, lw=0.9, ls=":", zorder=1.8, label="selection floor (run 7), 97.5 %")
    fig.legend(loc="outside lower center", ncol=3)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("non-zero weights $K$ (decreasing to the right)")
    ax.set_ylabel("public-test accuracy, %")
    save(fig, "c_search.pdf")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fns = [fig_a_training, fig_a_logistic, fig_a_sweeps, fig_b_search, fig_b_trajectory, fig_b_network]
    if os.path.exists(os.path.join(RES, "c")):
        fns.append(fig_c_search)
    for fn in fns:
        fn()
