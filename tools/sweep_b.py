"""Run several mmnn_b configurations in parallel (one BLAS thread each) and
print the best validation S of each.

    python tools/sweep_b.py <synthetic_binary dir> <out root> <jobs> '<json list of overrides>'
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

data, root, jobs, cfgs = sys.argv[1], sys.argv[2], int(sys.argv[3]), json.loads(sys.argv[4])
exp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp_b.py")
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")


def run(k):
    out = os.path.join(root, f"cfg{k}")
    r = subprocess.run([sys.executable, "-I", exp, data, out, json.dumps(cfgs[k])],
                       capture_output=True, text=True, env=env)
    best = [ln for ln in r.stdout.splitlines() if ln.startswith("best")] or [r.stderr[-300:]]
    return f"{json.dumps(cfgs[k])}\n    {best[0]}"


with ThreadPoolExecutor(jobs) as ex:
    for line in ex.map(run, range(len(cfgs))):
        print(line, flush=True)
