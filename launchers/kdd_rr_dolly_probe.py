"""Replay complete rounds from one Dolly checkpoint without changing training state."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from kdd_rr_train import Directions, aggregate, scheduled


def load_pair(root):
    folders = root / "runs/dolly/seed-0"
    for _ in range(30):
        states = [torch.load(folders / arm / "checkpoint.pt", map_location="cpu", mmap=True,
                             weights_only=True) for arm in ("fedmezo", "round_robin")]
        if states[0]["round"] == states[1]["round"]:
            return states
        time.sleep(1)
    raise RuntimeError("could not read a matched checkpoint")


def effective_norm(weights):
    squared = 0.
    for a, b in zip(weights[::2], weights[1::2]):
        assert a.shape[0] == b.shape[1] == 128
        a, b = a.float(), b.float()
        squared += 4 * ((b.T @ b) * (a @ a.T)).sum(dtype=torch.float64).item()
    return math.sqrt(squared)


def build(root):
    # Use host RAM for FP32 initialization while the desktop GPU also runs training.
    model_dir = root / "verified-model"
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=False, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, local_files_only=True)
    if tok.pad_token is None:
        added = tok.add_special_tokens({"pad_token": "[PAD]"})
        base.resize_token_embeddings(len(tok), mean_resizing=False)
        for embedding in [base.get_input_embeddings(), base.get_output_embeddings()]:
            w = embedding.weight
            w[-added:].copy_(w[:-added].mean(0))
    model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, r=128, lora_alpha=256,
                                          lora_dropout=.05)).half().cuda().eval()
    model.config.use_cache = False
    return model, tok.pad_token_id


@torch.inference_mode()
def probe(root):
    torch.set_num_threads(2)
    states = load_pair(root)
    start = states[1]["round"]
    print(json.dumps(dict(checkpoint=start, source="round_robin", reference_norms=[
        effective_norm(s["weights"]) for s in states],
        official_loss=[s["history"][start] for s in states])), flush=True)
    model, pad_id = build(root)
    params = [p for p in model.parameters() if p.requires_grad]
    original = [p.cuda() for p in states[1]["weights"]]
    torch._foreach_copy_(params, original)
    data = torch.load(root / "data/dolly-0.pt", weights_only=True)
    dirs = {block: Directions(params, block) for block in (None, 0, 1, 2)}

    def batch(idx):
        x = data["input_ids"][idx][None, :].cuda()
        return dict(input_ids=x, labels=data["labels"][idx][None, :].cuda(), attention_mask=x.ne(pad_id))

    def dev():
        return sum(float(model(**batch(i)).loss) for i in data["holdout"]) / len(data["holdout"])

    def slope(direction, seed, x):
        direction.change(seed, .001)
        plus = model(**x).loss
        direction.change(seed, -.002)
        minus = model(**x).loss
        v = float((plus - minus) / .002)
        direction.change(seed, .001)
        return v

    initial = dev()
    if abs(initial - states[1]["history"][start]) > 1e-5:
        raise ValueError(("reference loss mismatch", initial, states[1]["history"][start]))
    slopes = []
    for t in range(start + 1, start + 4):
        for c, ids in enumerate(data["clients"]):
            block = (c + t - 1) % 3
            for idx, seed in list(scheduled(0, t, c, ids, True))[::3]:
                if not (data["labels"][idx][1:] != -100).any():
                    continue
                x = batch(int(idx))
                pair = []
                for direction in (dirs[None], dirs[block]):
                    torch._foreach_copy_(params, original)
                    pair.append(slope(direction, seed, x))
                slopes.append(pair)
    values = np.asarray(slopes)
    assert np.isfinite(values).all()
    print(json.dumps(dict(paired_directions=len(slopes), rms_slopes=np.sqrt((values**2).mean(0)).tolist(),
                          median_abs_slopes=np.median(abs(values), axis=0).tolist(),
                          zero_counts=(values==0).sum(0).tolist(), initial_loss=initial)), flush=True)
    for t in range(start + 1, start + 4):
        updates = []
        results = {}
        for method in ["fedmezo", "round_robin"]:
            blocked = method == "round_robin"
            schedules = [list(scheduled(0, t, c, ids, blocked)) for c, ids in enumerate(data["clients"])]
            counts = [sum(bool((data["labels"][i][1:] != -100).any()) for i, _ in steps)
                      for steps in schedules]
            output = [torch.empty_like(p) for p in params]
            for c, steps in enumerate(schedules):
                block = (c + t - 1) % 3 if blocked else None
                direction = dirs[block]
                torch._foreach_copy_(params, original)
                for idx, seed in steps:
                    v = slope(direction, seed, batch(int(idx)))
                    if not math.isfinite(v):
                        assert not (data["labels"][idx][1:] != -100).any()
                        continue
                    direction.change(seed, 1e-5, v)
                aggregate(output, params, direction, block, c, counts[c] / sum(counts))
            torch._foreach_copy_(params, output)
            delta = [p.float() - w.float() for p, w in zip(output, original)]
            norm = math.sqrt(sum(x.square().sum(dtype=torch.float64).item() for x in delta))
            results[method] = dict(norm=norm, loss=dev())
            updates.append(delta)
        dot = sum((x*y).sum(dtype=torch.float64).item() for x,y in zip(*updates))
        base_norm, block_norm = (results[m]["norm"] for m in ("fedmezo", "round_robin"))
        for name, scale in [("matched", base_norm/block_norm), ("double", 2.)]:
            for p, w, delta in zip(params, original, updates[1]):
                p.copy_(w.float() + scale*delta)
            results[name] = dict(scale=scale, loss=dev())
        print(json.dumps(dict(probe_round=t, source_round=start, initial_loss=initial,
                              update_cosine=dot/(base_norm*block_norm), results=results)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    probe(parser.parse_args().root)
