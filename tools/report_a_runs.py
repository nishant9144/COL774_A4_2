"""Run all part (a) report experiments in parallel (one BLAS thread each) and
write report/results/a/<name>.json.

    python tools/report_a_runs.py <synthetic_binary dir> <example_long_run param.txt> [jobs]
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "results", "a")
NO_SHRINK = {"E_w": 1000, "lam_head": 0, "lam_hidden": 0}

RUNS = [  # name, overrides of example_long_run, loss
    ("svm_base", {}, "svm"),
    ("svm_plain", NO_SHRINK, "svm"),
    ("log_plain", dict(NO_SHRINK, epochs=120), "logistic"),
    ("log_shrink", {}, "logistic"),
    *[(f"lh_{v}", {"lam_head": v}, "svm") for v in (0, 0.0005, 0.001, 0.004, 0.008, 0.016)],
    *[(f"lhid_{v}", {"lam_hidden": v}, "svm") for v in (0, 3e-05, 0.0003, 0.001)],
    *[(f"ew_{v}", {"E_w": v}, "svm") for v in (1, 5, 10, 25, 40)],
    *[(f"seed_{v}", {"seed": v}, "svm") for v in (1, 2)],
]


def run(spec, data_dir, param_path):
    name, overrides, loss = spec
    out = os.path.join(OUT, f"{name}.json")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "report_a.py"), data_dir, param_path,
                        out, json.dumps(overrides), loss], capture_output=True, text=True, env=env)
    return f"{name}: {'ok' if r.returncode == 0 else 'FAILED ' + r.stderr[-300:]}"


def main(data_dir, param_path, jobs=11):
    os.makedirs(OUT, exist_ok=True)
    with ThreadPoolExecutor(int(jobs)) as ex:
        for line in ex.map(lambda s: run(s, data_dir, param_path), RUNS):
            print(line, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
