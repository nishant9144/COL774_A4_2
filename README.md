# COL774 Assignment 4.2: Maximum-Margin Sparse Neural Networks

| file | part | what it does |
|---|---|---|
| `mmnn_a.py` | (a) | Algorithm 1 from first principles (numpy): tanh MLP, hinge loss on a linear SVM head, soft-threshold shrink, freezing and backward cascade, `trace.txt` with the stopping criterion. |
| `mmnn_b.py` | (b) | Competitive sparse network within the 10-minute budget (numpy only). |
| `training.py` | (c) | Sparse GenderInception on CelebA (PyTorch, Kaggle T4): K = 55,609 at 98.08 % public accuracy. |
| `tools/` | | Verification and experiment scripts (not part of the submission). |

Course material (statement PDF, datasets, checker scripts, reference weights)
is deliberately not in this repository.

## Usage

```bash
python mmnn_a.py <input_path> <output_path> <param.txt>
python mmnn_b.py <input_path> <output_path>
python training.py <input_path> <output_path> ['<json overrides>']
sh kaggle/push.sh <kaggle user> <run name> ['<json overrides>']   # runs training.py on a Kaggle T4
```

The conda environment (`conda env create -f environment.yml`, then
`conda activate col774_a4p2`) matches the evaluation machine: Python 3.12 and
numpy 1.26.4.

## Part (a): verification

`tools/verify_a.py` runs every configuration of the checker archive with a
debugging hook that dumps the weights at the seven checkpoints (`init`,
`iter1`, `iter2`, `epoch1`, `shrink1`, `freeze1`, `final`) and compares each
with the course's `check_weights.py`:

```bash
python -I tools/verify_a.py <synthetic_binary> <checker_dir> <out_dir>
```

Result: all five configurations (`part_a_tanh`, `part_a_adaptive`,
`part_a_deep`, `part_a_warmup`, `example_long_run`) match the reference
**exactly** at every checkpoint (norm MSE = norm MAE = max rel = 0, zero
mismatch = 0) and every `trace.txt` is identical, including the 50-epoch
`example_long_run` (public test: M = 33, K = 444, S = 477). This holds with
numpy 2.5.2 and with numpy 1.26.4 (the version on the evaluation machine,
Python 3.12): 88 of 88 layer comparisons exact under both.

Implementation notes: weights stay float32 and are updated in place, all
activations/gradients are float64, the gradients of every layer are computed
from the weights before the iteration, and the shrink/freeze code is the
statement's code verbatim.

## Part (b): method

Observation: the label is the parity of the signs of the 10 (z-scored)
features, times a global sign, with an empty band of +-0.165 around every cut.
So the classifier is right or wrong per *cell* (1024 cells, about 20 test
points each), and the ideal network is
10 single-feature "binarising" units -> a few threshold units on their sum ->
SVM head.

Pipeline (`mmnn_b.py`), restarted from new random weights until the budget is
used, keeping the network with the best validation `S = M + K`:

1. warm-up: 8 epochs of shuffled mini-batch SGD with the hinge loss on
   `[10, 64, 32, 1]` (eta = 1/sqrt(epoch), batch 64);
2. constraint phase: 16 epochs with the shrink (lambda_head = 0.002,
   lambda_hidden = 1e-4), freezing and cascade after every epoch;
3. 3 rounds of greedy pruning + 2 fine-tune epochs. Pruning visits the
   surviving weights by magnitude and freezes one at zero when that costs
   fewer than `N_train / 20000` extra training mistakes (one weight costs the
   same as one test mistake in S). Removal is evaluated incrementally from
   cached activations (only one column of one layer changes), so a round takes
   seconds. Units left with no inputs are folded into the next layer's bias
   (or simply removed if their bias is 0); units with no outputs are removed
   by the cascade.

Safety: a hard internal deadline at 480 s from process start (graded limit
600 s), `w_*.npy` and `my_params.txt` written atomically whenever the best
network improves (a valid network is on disk from the first second), the same
architecture for every restart so `my_params.txt` line 3 always matches, BLAS
pinned to one thread, nothing printed.

Typical result: 10 binarisers with zero bias (10 weights), 8 threshold units
reading all 10 (88), head (9): K = 107, with 2 wrong cells. The two wrong
cells are always the two where all 10 binarisers agree: the outer two
threshold units are never learned in time (see the experiment log).

Known limit: only about 29 % of restarts reach this clean structure; the
others end at S of about 160-230 because some first-layer units keep reading
6-10 inputs. With 5-10 restarts in the budget, the chance that none is clean
is about 3-18 %, and the result is then roughly S 160-180.

### Results

| data | public test (used for selection) | held-out test | wall time |
|---|---|---|---|
| released `synthetic_binary` | M 32, K 107, **S 139** | (not available) | 480 s |
| generated, seed 1, labels flipped | S 145 | M 40, K 107, **S 147** | 480 s |
| generated, seed 2 | S 145 | M 37, K 109, **S 146** | 480 s |
| generated, seed 3, labels flipped | S 137 | M 33, K 107, **S 140** | 480 s |

The generated sets come from `tools/make_synthetic.py` (same construction:
uniform points, empty band of width 0.1 around each cut, z-scored with the
training statistics) with a third 20,000-row split the program never sees.
Timings are on an i7-1255U; the deadline is wall-clock, so a slower grader
CPU means fewer restarts, not an overrun. The released-data row is a plain
`python -I mmnn_b.py <data> <out>` run: 480.2 s wall time, nothing printed,
and `check_part_b.py` reports no problems.

See `docs/part_b_experiments.md` for the search, including what did not work.

## Part (c): method and results

`training.py` is the SVM-head method of the statement applied to all of
InceptionV3: starting from `base_model.pt`, hinge loss on `head[-1]`, and
after every SGD step a soft-threshold shrink of every conv and linear weight
with c = lr * lambda (lambda_hidden = 5e-3, lambda_head = 1e-4). SGD with
Nesterov momentum 0.9, lr 0.01 with a cosine decay over 10 epochs, batch 128,
fp16 autocast, horizontal flips. Exact zeros are frozen with masks at the end
of every epoch and the masks are applied after every step. After every epoch
it scores the public test as `check_part_c.py` does (eval mode, float32, no
TF32) and keeps the sparsest model with public accuracy >= 0.975 in
`sparse_model.pt`; `progress.json` records every epoch.

Result (Kaggle T4, 0.40 h): K = 55,609 of 24,373,088 weights, public accuracy
98.08 %, both confirmed on CPU with `check_part_c.py`. The submitted file is
`kaggle/output/col774-a4c-shrink2/sparse_model.pt`.

The same script also does gradual magnitude pruning (`"stages" > 0`), which we
tried first; it is worse (K = 462,761 at 97.58 %). The runs in the report:

| run | overrides |
|---|---|
| 1. pruning, 2 epochs per stage | `{"lam_hidden": 0, "hinge_epochs": 1, "stages": 24, "epochs_per_stage": 2, "finetune_epochs": 2}` |
| 2. shrink, lambda 5e-4 | `{"lam_hidden": 5e-4}` |
| 3. shrink, lambda 5e-3 (final) | none |
| 4. pruning, 5 epochs per stage | `{"lam_hidden": 0, "hinge_epochs": 1, "stages": 24, "epochs_per_stage": 5, "finetune_epochs": 4}` |

`kaggle/push.sh` uploads `training.py` as a private dataset and pushes a
script kernel that runs it on a T4; download the results with
`kaggle kernels output <user>/<run name> -p kaggle/output/<run name>`.

## Report

`report/report.pdf` is built from `report/report.template.html`. Every table
in it is generated from the result files in `report/results/`, and the figures
come from `report/make_figures.py`:

```bash
python -I tools/report_a_runs.py <synthetic_binary> <checker>/checker_weights/example_long_run/param.txt
python -I tools/report_b_collect.py <synthetic_binary> <dir with the final w_*.npy>
python -I report/make_figures.py
python -I report/build_report.py    # prints the HTML to PDF with headless Chrome
```

`report_a_runs.py` runs the 21 part (a) experiments in parallel (about 7
minutes). Part (b) uses the logs in `report/results/b/logs`.

Part (c) uses the `progress.json` of every Kaggle run, copied to
`report/results/c/` under the names listed in `C_RUNS` of `build_report.py`,
and `blocks.json` from `tools/report_c_blocks.py <dataset dir> sparse_model.pt
report/results/c/blocks.json`.
