import os
import subprocess
import sys


def find(name):
    return next(root for root, _, files in os.walk("/kaggle/input") if name in files)


cmd = [sys.executable, os.path.join(find("training.py"), "training.py"),
       find("base_model.pt"), "/kaggle/working"]
overrides = ''
if overrides:
    cmd.append(overrides)
subprocess.run(cmd, check=True)
