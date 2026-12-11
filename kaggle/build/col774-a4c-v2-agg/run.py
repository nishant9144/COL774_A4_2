import os
import subprocess
import sys


def find(name):
    return next(root for root, _, files in os.walk("/kaggle/input") if name in files)


cmd = [sys.executable, os.path.join(find("training.py"), "training.py"),
       find("base_model.pt"), "/kaggle/working"]
overrides = '{"lam_hidden": 7e-3, "res_power": 0.35, "lam_bn": 1.5e-3, "snap_targets": [12000, 7500, 5000, 3400, 2300, 1600, 1100, 800]}'
if overrides:
    cmd.append(overrides)
subprocess.run(cmd, check=True)
