"""Evaluate frozen Dolly adapters at two inference scales on the original held-out set."""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import torch
from kdd_rr_dolly_probe import build, effective_norm


@torch.inference_mode()
def evaluate(root):
    torch.set_num_threads(2)
    model, pad = build(root)
    params = [p for p in model.parameters() if p.requires_grad]
    layers = [module for module in model.modules() if hasattr(module, "lora_A") and "default" in module.lora_A]
    scales = [module.scaling["default"] for module in layers]
    assert len(layers) * 2 == len(params) and all(s == 2 for s in scales)
    data = torch.load(root / "data/dolly-0.pt", weights_only=True)
    raw = [json.loads(line) for line in (root / "data/dolly.jsonl").read_text().splitlines()]
    cats = [raw[i]["category"] for i in data["holdout"]]
    print(json.dumps({"sample_counts": Counter(cats), "clients": [len(c) for c in data["clients"]]}), flush=True)
    for name in ("step_round_robin", "round_robin", "fedmezo"):
        folder = root / "runs/dolly/seed-0" / name
        state = torch.load(folder / "checkpoint.pt", weights_only=True, map_location="cpu", mmap=True)
        assert state["round"] == 500
        for param, saved in zip(params, state["weights"], strict=True):
            param.copy_(saved)
        norm = effective_norm(state["weights"])
        for factor in (1.0, 0.5):
            for module, scale in zip(layers, scales):
                module.scaling["default"] = factor * scale
            losses = []
            for i in data["holdout"]:
                x = data["input_ids"][i][None, :].cuda()
                y = data["labels"][i][None, :].cuda()
                losses.append(float(model(input_ids=x, attention_mask=x.ne(pad), labels=y).loss))
            mean = sum(losses) / len(losses)
            assert math.isfinite(mean) and (factor != 1 or abs(mean - state["history"][500]) < 1e-6)
            by_cat = {c: sum(v for k, v in zip(cats, losses) if k == c)/cats.count(c) for c in sorted(set(cats))}
            print(json.dumps(dict(method=name, factor=factor, loss=mean, effective_norm=norm,
                                  by_category=by_cat, losses=losses)), flush=True)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
