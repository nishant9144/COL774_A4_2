import os
import subprocess
import sys


def find(name):
    return next(root for root, _, files in os.walk("/kaggle/input") if name in files)


cmd = [sys.executable, os.path.join(find("training.py"), "training.py"),
       find("base_model.pt"), "/kaggle/working"]
overrides = '{"lam_hidden": 5e-3, "hinge_epochs": 10, "stages": 0, "finetune_epochs": 0}'
if overrides:
    cmd.append(overrides)
subprocess.run(cmd, check=True)
