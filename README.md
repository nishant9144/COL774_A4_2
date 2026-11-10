# COL774 Assignment 4.2: Maximum-Margin Sparse Neural Networks

| file | part | what it does |
|---|---|---|
| `mmnn_a.py` | (a) | Algorithm 1 from first principles (numpy): tanh MLP, hinge loss on a linear SVM head, soft-threshold shrink, freezing and backward cascade, `trace.txt` with the stopping criterion. |
| `mmnn_b.py` | (b) | Competitive sparse network within the 10-minute budget (numpy only). |
| `training.py` | (c) | Sparse GenderInception on CelebA (PyTorch, Kaggle T4). Smoke-tested only; **not yet trained on Kaggle**. |
| `tools/` | | Verification and experiment scripts (not part of the submission). |

Course material (statement PDF, datasets, checker scripts, reference weights)
is deliberately not in this repository.

## Usage

```bash
python mmnn_a.py <input_path> <output_path> <param.txt>
python mmnn_b.py <input_path> <output_path>
python training.py <input_path> <output_path>      # on Kaggle
```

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

## Part (c): status

`training.py` starts from `base_model.pt`, adapts it to the hinge loss on
`head[-1]` (with the 1-norm shrink on the head), then prunes gradually: 24
stages of a cubic schedule up to 99.7 % zero weights, each followed by 2
epochs of fine-tuning. Weights are ranked globally by magnitude, with conv
weights scaled by their batch-norm gain, and no layer may become sparser than
a fifth of the average density (without this floor a CPU test emptied both
hidden head layers, which cuts the network). Masks are re-applied after every
optimiser step, and exact zeros are frozen at the end of every epoch. After
every epoch it scores the public test as `check_part_c.py` does (eval mode,
float32, no TF32) and keeps the sparsest model with public accuracy >= 0.975
in `sparse_model.pt`, written atomically. `progress.json` records every epoch
for the report. If a stage drops the accuracy below 0.955, pruning stops and
the last model is fine-tuned.

Because this is not exactly the method of Section B.7 (shrink of every weight,
freezing), the report must also say what that method gives. The same script
runs it when given a JSON override as a third argument (the lambda here is a
first guess, not tuned):

```
!python training.py <dataset> /kaggle/working/shrink '{"lam_hidden": 5e-4, "hinge_epochs": 10, "stages": 0, "finetune_epochs": 0}'
```

Verified: CPU smoke runs of both modes with the dataset's real `model.py`
(24,373,088 weights) and a few hundred random images. All stages run, the
saved state dict loads with `strict=True`, K follows the schedule (pruning)
or falls epoch by epoch (shrink). Not verified: accuracy, sparsity reached
and run time on real data. Those need a Kaggle T4 run:

```
!python training.py /kaggle/input/celeba-dataset-for-max-margin-neural-networks /kaggle/working
```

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

Still to do: the part (c) results. After the Kaggle run, copy `progress.json`
to `report/results/c/`, run `tools/report_c_blocks.py <dataset dir>
sparse_model.pt report/results/c/blocks.json`, and rebuild. The entry number
on the title page is a placeholder.
