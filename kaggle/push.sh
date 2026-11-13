#!/bin/sh
# Run training.py on a Kaggle T4:
#   sh kaggle/push.sh <kaggle user> <run name> ['<json overrides>']
# training.py is uploaded as a private dataset (<user>/col774-a4-code) and a
# small script runs "python training.py <dataset> /kaggle/working [overrides]".
# Results:  kaggle kernels output <user>/<run name> -p kaggle/output/<run name>
set -e
user=$1
run=$2
overrides=${3:-}
dir=$(cd "$(dirname "$0")" && pwd)
code="$dir/build/code"
job="$dir/build/$run"
mkdir -p "$code" "$job"

# 1. upload training.py
cp "$dir/../training.py" "$code/"
cat > "$code/dataset-metadata.json" <<EOF
{"title": "col774-a4-code", "id": "$user/col774-a4-code", "licenses": [{"name": "CC0-1.0"}]}
EOF
if kaggle datasets status "$user/col774-a4-code" >/dev/null 2>&1; then
    kaggle datasets version -p "$code" -m "update training.py" -q
else
    kaggle datasets create -p "$code" -q
fi
sleep 5
until kaggle datasets status "$user/col774-a4-code" 2>/dev/null | grep -q ready; do sleep 10; done

# 2. the script that runs it
cat > "$job/run.py" <<EOF
import os
import subprocess
import sys


def find(name):
    return next(root for root, _, files in os.walk("/kaggle/input") if name in files)


cmd = [sys.executable, os.path.join(find("training.py"), "training.py"),
       find("base_model.pt"), "/kaggle/working"]
overrides = '$overrides'
if overrides:
    cmd.append(overrides)
subprocess.run(cmd, check=True)
EOF
cat > "$job/kernel-metadata.json" <<EOF
{
  "id": "$user/$run",
  "title": "$run",
  "code_file": "run.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": false,
  "dataset_sources": ["arush7/celeba-dataset-for-max-margin-neural-networks", "$user/col774-a4-code"]
}
EOF
kaggle kernels push -p "$job" --accelerator NvidiaTeslaT4
