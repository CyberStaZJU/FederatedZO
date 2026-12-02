"""Read paired metrics and validate their committed checkpoint and query budget."""
import argparse
import json
import math
from pathlib import Path

import torch


def summarize(run):
    arms = ["fedmezo", "round_robin"]
    records = []
    for arm in arms:
        folder = run / arm
        state = torch.load(folder / "checkpoint.pt", weights_only=True, map_location="meta")
        metrics = {int(k): v for k, v in json.loads((folder / "metrics.json").read_text()).items()}
        if state["history"] != metrics or state["round"] != max(metrics):
            raise ValueError(f"metrics and checkpoint differ in {folder}")
        if state["manifest"] != json.loads((folder / "manifest.json").read_text()):
            raise ValueError(f"manifest mismatch in {folder}")
        if not all(math.isfinite(v) for v in metrics.values()):
            raise ValueError(f"nonfinite loss in {folder}")
        records.append((state["manifest"], metrics))
    (manifest, original), (other_manifest, modified) = records
    if manifest != other_manifest or original[0] != modified[0]:
        raise ValueError(f"pair differs in setup or initial loss in {run}")
    shared = sorted(original.keys() & modified.keys())
    end = shared[-1]
    expected = {0, 1, *range(10, end + 1, 10)}
    if end >= 1 and set(shared) != expected:
        raise ValueError(f"missing matched evaluations in {run}")
    return dict(task=manifest["task"], round=end, forwards=end * manifest["clients"] * manifest["local_steps"] * 2,
                fedmezo=original[end], round_robin=modified[end], advantage=original[end]-modified[end],
                initial=original[0], seed=manifest["seed"], learning_rate=manifest["learning_rate"],
                heldout=manifest["heldout"], gpu=manifest["gpu"],
                best_fedmezo=min(original[t] for t in shared), best_round_robin=min(modified[t] for t in shared))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for run in sorted((args.root / "runs").glob("*/seed-0")):
        print(json.dumps(summarize(run)), flush=True)
