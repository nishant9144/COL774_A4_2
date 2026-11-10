"""Run mmnn_b with config overrides and print the search history of every
restart, then score the written network with the course's check_part_b.py.

    python tools/exp_b.py <synthetic_binary dir> <out dir> '<json overrides>' [checker dir]
"""

import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mmnn_b  # noqa: E402

data, out = sys.argv[1], sys.argv[2]
cfg = dict(mmnn_b.CFG, **json.loads(sys.argv[3] if len(sys.argv) > 3 else "{}"))
checker = sys.argv[4] if len(sys.argv) > 4 else os.path.expanduser("~/Desktop/A4p2_data/checker")
mmnn_b.START = time.time()
best, trainers = mmnn_b.main(["", data, out], cfg)
for t in trainers:
    print(f"--- restart {t.restart}")
    for stage, ep, m, k, s in t.history:
        print(f"{stage:9s} ep {ep:3d}  M {m:7.1f}  K {k:5d}  S {s:7.1f}")
print(f"best (S, M, K, restart, epochs) = {best.stats}  time {time.time() - mmnn_b.START:.0f}s")
print(subprocess.run([sys.executable, "-I", os.path.join(checker, "check_part_b.py"), out, data],
                     capture_output=True, text=True).stdout)
