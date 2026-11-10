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

## 6. Not tried / possible next steps

* Getting all 1024 cells right with 9-10 threshold units (K about 120-130,
  M about 0) would beat the current 8-unit optimum (K 107 + 2 cells, S about
  145); the [10,128,64,1] warm-up does reach 0 errors but the constraint phase
  loses cells.
* Bottleneck designs (binarise -> one "sum" unit -> thresholds on a scalar)
  would need only about 50 weights but did not train from random weights.
