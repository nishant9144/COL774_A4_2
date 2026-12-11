"""Run mmnn_a on every checker configuration, dumping the seven checkpoints,
and compare each against the reference with the course's check_weights.py.

    python tools/verify_a.py <synthetic_binary dir> <checker dir> <out dir>
"""

import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "zip"))
import mmnn_a  # noqa: E402


def main(data_dir, checker_dir, out_dir):
    X, y = mmnn_a.load_data(data_dir)
    cfg_root = os.path.join(checker_dir, "checker_weights")
    for cfg in sorted(os.listdir(cfg_root)):
        cdir = os.path.join(cfg_root, cfg)
        p = mmnn_a.read_params(os.path.join(cdir, "param.txt"))
        odir = os.path.join(out_dir, cfg)
        refs = [c for c in os.listdir(cdir) if os.path.isdir(os.path.join(cdir, c))]

        def hook(tag, W):
            if tag in refs:
                os.makedirs(os.path.join(odir, tag), exist_ok=True)
                for l, w in enumerate(W, 1):
                    np.save(os.path.join(odir, tag, f"w_{l}.npy"), w)

        W, lines = mmnn_a.train(X, y, p, hook=hook)
        with open(os.path.join(odir, "final", "trace.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        for tag in ["init", "iter1", "iter2", "epoch1", "shrink1", "freeze1", "final"]:
            if tag in refs:
                r = subprocess.run([sys.executable, "-I", os.path.join(checker_dir, "check_weights.py"),
                                    os.path.join(odir, tag), os.path.join(cdir, tag)],
                                   capture_output=True, text=True)
                body = r.stdout.split("-" * 75)[-1].rstrip()
                print(f"=== {cfg}/{tag}{body}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
