# Part (b): search log

S is measured on the released `public_test.npz` (20,000 rows) unless noted.
Reference: the part (a) example (`example_long_run`) scores M = 33, K = 444,
S = 477. Tools: `tools/exp_b.py` (one run with config overrides, prints the
history) and `tools/sweep_b.py` (several runs in parallel).

## 1. Data structure

`y = -prod_i sign(x_i)` on the released data (cut at 0 after z-scoring, empty
band |x_i| < 0.165). Errors therefore come in whole cells; one wrong cell is
about 195 training points / 20 test points. Any network that gets every cell
right has M close to 0 on resampled data, so S is essentially K plus 20 per
wrong cell.

## 2. Plain pipeline (warm-up -> shrink/freeze/cascade)

| arch | lambda_head / lambda_hidden | result |
|---|---|---|
| [10,32,16,1], 4 warm-up epochs, eta0 0.5 | 0.002 / 0.0005 | never learns (chance); shrink kills the net |
| [10,64,32,1], eta0 1.0, no shrink | - | learns at epoch 5-6 (sharp phase transition), M = 32 at epoch 8 |
| [10,32,32,1] | 0.002 / 1e-4, 20 sparse epochs | S = 327 before pruning (M 25, K 302) |
| [10,32,32,1] | 0.005 / 3e-4 | S = 262 before pruning |
| [10,32,32,1] | 0.01 / 1e-3 | 1 wrong cell group, M = 417 |

## 3. Greedy pruning + fine-tune (the big win)

Same [10,32,32,1] run: S 327 -> 176 after one prune round, 171 after
fine-tuning (M 23, K 148). The pruned net is 10 binarising units
(tanh(5.4 x_i + 0.3)), 6 threshold units, a 7-weight head.

A bug found here: folding a constant unit into a next-layer bias whose mask
was 0 (pruned earlier) let the next freeze wipe it, corrupting the network.
Fixed by un-freezing the receiving bias; the incremental evaluation now always
equals a full forward pass.

## 4. Variants

| change | result |
|---|---|
| shrink hidden biases (lam_bias 3e-4 / 1e-3) | 174 / 178: no gain |
| [10,64,32,1] | 139 (M 32, K 107) |
| [10,32,16,1], [10,24,24,1] | 145, 148 (K 107) |
| [10,32,32,16,1] | 153 (M 22, K 131) |
| lambda_head 0.001 / 0.003 | 169 / 173 |
| 4 fine-tune epochs, eta 0.1 | 171 (no change) |
| bottlenecks [10,16,1,16,1], [10,32,1,16,1], [10,32,2,16,1] | do not learn (chance) |
| [10,32,4,16,1] | S 292 (K 75 but 11 wrong cells) |
| fine-tuning the K = 107 net (hinge or squared hinge, eta 0.01-1.0, momentum 0.9) | errors fixed at exactly 2 cells: a stable local optimum |
| [10,128,64,1] | dense warm-up reaches **0** validation errors (epoch 21), but the shrink loses a cell in the first constraint epoch; best S 150-264, 2-4x slower |
| lambda ramp (start 2^-5 / 2^-8 smaller, doubling) | no clear gain (143-166) |

Seed spread for the final recipe (warm-up 8, sparse 16, prune 3):

| arch | seeds 11 / 12 / 13 / 14 |
|---|---|
| [10,64,32,1] | 209 / 158 / 195 / 143 |
| [10,32,32,1] | 318 / 155 / 196 / 192 |
| [10,64,16,1] | 150 / 150 / 224 / 175 |

The spread motivates restarts inside the budget, keeping the best validation S.

## 5. Final program

`python mmnn_b.py` on the released data (8 min on an i7-1255U): public test
M = 32, K = 108, S = 140 (selected on that same set, so optimistic).

Held-out estimate on freshly generated datasets (`tools/make_synthetic.py`,
other seeds, labelling flipped for odd seeds), scored on a third split that
the program never sees:

| dataset | public S | held-out M / K / S |
|---|---|---|
| seed 1, flipped | 145 | 40 / 107 / 147 |
| seed 2 | 145 | 37 / 109 / 146 |
| seed 3, flipped | 137 | 33 / 107 / 140 |

Public and held-out S differ by 1-3: selecting on public_test does not
overfit, because errors are whole cells.

## 6. Review round: where the remaining S comes from

Released data, validation S on public_test. "Per seed" means one restart
(`Trainer` with that seed) run to the end.

**The two wrong cells.** In all four saved networks (released data and the
three generated sets) the test mistakes fall in exactly two cells, and the two
cell ids always sum to 1023: they are complements. They are the two cells
where all 10 learned binarisers agree (|s| = 10 in the network's own
orientation). The 8 threshold units cover the 8 inner steps of s; the two
outer ones (s = +-9) are missing. Each would cost 12 weights (10 inputs,
bias, head weight) and fix one cell (about 20 test points).

**Why they are missing.** Dense training (no shrink, 40 epochs, 8 restarts)
learns everything but those cells by epoch 6-8, then sits at M = 19-32 for
5-20 epochs, and learns them at epoch 13-28 (M 0-1). The constraint phase
starts at epoch 9, before that. A longer warm-up does not help:

| change | best S over the restarts that fit in 480 s |
|---|---|
| baseline | 139 |
| warm-up 16 | 152 |
| warm-up 16, lambda_head 5e-4 | 161 |
| warm-up 16, lambda_head 1e-3 | 157 |
| lambda_head 5e-4 | 141 |

Restarts whose warm-up had learned the corners (M = 1) lost them again in the
constraint phase in 5 of 6 cases; the sixth kept them but ended with K = 276.
Fewer restarts fit in the budget.

**Restart variance.** Only some restarts reach the clean structure. The others
keep 3-7 first-layer units that read 6-10 inputs, next to the single-input
binarisers, and greedy weight pruning cannot remove them (each of their
weights is needed). A stronger shrink on layer 1 helps the average a little,
not the best case:

| lambda_hidden, layer 1 / layer 2 | S, seeds 0-5 | mean |
|---|---|---|
| 1e-4 / 1e-4 (baseline) | 139 227 181 227 213 198 | 198 |
| 3e-4 / 1e-4 | 139 203 183 189 199 177 | 182 |
| 1e-3 / 1e-4 | 152 178 206 183 191 184 | 182 |

(The per-layer lambda was a temporary code change and was not kept.)

**Unit pass (tried, not adopted).** After the prune rounds, remove each
first-layer unit that still reads several inputs, fine-tune 2 epochs, revert
unless the validation S went down, then prune and fine-tune once more
(`tools/unit_pass_b.py`):

| | S, seeds 0-5 | mean |
|---|---|---|
| baseline + unit pass | 139 180 155 152 152 176 | 159 |
| layer-1 lambda 3e-4 + unit pass | 139 177 161 169 165 164 | 163 |

Each messy restart gets much better, but it costs 8-29 s, and the final
network is the best over restarts, which is almost always a clean one.
End to end (480 s, 8 runs in parallel, held-out split for the generated sets):

| data | without (restarts) | with unit pass in every restart (restarts) |
|---|---|---|
| released (public test) | 140 (5) | 139 (5) |
| seed 1, flipped | 147 (9) | 147 (5) |
| seed 2 | 146 (8) | 146 (6) |
| seed 3, flipped | 140 (10) | 147 (7) |

Fewer restarts fit in the budget, and on seed 3 the best network came from
the 9th restart, which the slower version never reached. Clean restarts were
about 9 in 31 (29 %), so with 5-10 restarts the chance of none is about 3-18 %;
only in that case would the unit pass pay off. Not adopted, to keep the
program simple. A cheaper variant would run it once, at the end, on the best
network only.

**Fold fix (adopted).** A unit with no live inputs and a zero bias outputs
exactly 0, but its outgoing weights were kept (1 wasted weight in the
released-data network). The fold now removes such units too. Checked on 300
random sparse networks: the output changes by at most 2.4e-7 (float32
rounding), and no input-less unit keeps an outgoing weight (the old fold
fails that check).

**Final check.** The submitted version (fold fix, plus a rewrite of `prune`
for readability that gives bit-identical histories and weights) against the
previous one, 8 runs in parallel, held-out split for the generated sets:

| data | previous | final |
|---|---|---|
| released (public test) | 140 | 139 (K 108 -> 107) |
| seed 1, flipped | 147 | 147 |
| seed 2 | 146 | 146 |
| seed 3, flipped | 142 (140 in an earlier run) | 140 |

Differences on seed 3 come from which restarts fit in the budget, which
depends on the machine load.

## 7. Not tried / possible next steps

* Getting all 1024 cells right with 10 threshold units (K about 131, M about
  0) would beat the current 8-unit optimum (K 107 + 2 cells, S about 140-147);
  see section 6 for why the corner cells are not learned in time.
* Bottleneck designs (binarise -> one "sum" unit -> thresholds on a scalar)
  would need only about 50 weights but did not train from random weights.
