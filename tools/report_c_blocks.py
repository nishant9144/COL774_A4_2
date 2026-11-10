"""Per-block summary of a part (c) model for the report: non-zero weights
(grouped into blocks as check_part_c.py does) and the conv output channels
whose filters are entirely zero.

    python tools/report_c_blocks.py <dir with model.py> <sparse_model.pt> <out.json>
"""

import json
import sys

import torch
from torch import nn


def main(model_dir, weights, out_path):
    sys.path.insert(0, model_dir)
    from model import GenderInception  # noqa: E402

    model = GenderInception()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    blocks = {}
    for name, m in model.named_modules():
        if not isinstance(m, (nn.Conv2d, nn.Linear)):
            continue
        b = blocks.setdefault(".".join(name.split(".")[:2]),
                              {"nonzero": 0, "weights": 0, "channels": 0, "zero_channels": 0})
        w = m.weight.detach()
        b["nonzero"] += int(torch.count_nonzero(w))
        b["weights"] += w.numel()
        if isinstance(m, nn.Conv2d):
            b["channels"] += w.shape[0]
            b["zero_channels"] += int((w.flatten(1).abs().sum(1) == 0).sum())
    with open(out_path, "w") as f:
        json.dump(blocks, f, indent=1)
    print(f"K = {sum(b['nonzero'] for b in blocks.values()):,} in {len(blocks)} blocks -> {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
