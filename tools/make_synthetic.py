"""Generate a synthetic_binary-style dataset (10-d checkerboard with an empty
band of width 0.1 around each cut), to test part (b) on unseen data.

    python tools/make_synthetic.py <out dir> <seed> [flip 0/1]

Writes train.npz (200,000 rows), public_test.npz and private_test.npz (20,000
rows each), z-scored with the training mean and standard deviation.
"""

import os
import sys

import numpy as np


def sample(rng, n, d=10, gap=0.05):
    # each coordinate uniform on [0, 0.5 - gap] U [0.5 + gap, 1]
    u = rng.uniform(0, 1 - 2 * gap, (n, d))
    return np.where(u < 0.5 - gap, u, u + 2 * gap)


def main(out, seed, flip):
    rng = np.random.default_rng(seed)
    parts = {"train": 200000, "public_test": 20000, "private_test": 20000}
    raw = {k: sample(rng, n) for k, n in parts.items()}
    mu, sd = raw["train"].mean(0), raw["train"].std(0)
    os.makedirs(out, exist_ok=True)
    for k, x in raw.items():
        y = np.prod(np.where(x > 0.5, 1, -1), axis=1) * (-1 if flip else 1)
        np.savez(os.path.join(out, f"{k}.npz"), x=((x - mu) / sd).astype(np.float32),
                 y=y.astype(np.int64))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
