"""One-round, isolated real-model preflight for a BFIC-GLUE task.

Loads the actual OPT-1.3B, checks the data files and the 20-client Dirichlet
partition against batch 4, runs exactly one evaluation and one training
round (100 forwards), and reports wall time / peak memory. Writes no formal
result: all outputs go to a temporary directory and stdout.
"""
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from bfic_config import (SOURCE, PARAMETERS, TASKS, ROUNDS, build_config)
from bfic_features import inspect_layout, build_probes


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@torch.inference_mode()
def main():
    root = Path(sys.argv[1]).resolve()
    task_name = sys.argv[2]
    if task_name not in TASKS:
        raise RuntimeError(f"unsupported task: {task_name}")
    source = root / "manifests" / SOURCE
    sys.path.insert(0, str(source))
    from acl_table1_tasks import Task, client_partition
    from zo_cuda_directions import CudaDirections
    from bfic_entry import participants
    from bfic_model import BFICModel

    cfg = build_config(source, 0, "bfic_decaytrust", task_name)
    for name, expected in (dict(cfg["data_sha256"]) |
                           {"opt_sst2_v1/assets/opt/pytorch_model.bin":
                            cfg["opt_weights_sha256"]}).items():
        assert sha256(root / name) == expected, name
    if torch.cuda.device_count() != 1 or torch.ones(1, device="cuda").item() != 1:
        raise RuntimeError("CUDA preflight failed")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    task = Task(root / "acl_table1", task_name, cfg["model"], cfg)
    assert task.flat.numel() == PARAMETERS and task.flat.dtype == torch.float32
    all_params, linear_blocks = inspect_layout(task.model, task.flat)
    probes = build_probes(linear_blocks)
    parts = client_partition(task.data["train"]["label"], cfg["clients"],
                             cfg["alpha"], cfg["seed"])
    min_part = min(len(p) for p in parts)
    ids = participants(cfg, 1)
    assert len(parts) == 20
    if min_part < cfg["batch_size"]:
        print(json.dumps(dict(check="preflight", task=task_name, passed=False,
                              reason="client partition smaller than batch size",
                              min_part=min_part, batch_size=cfg["batch_size"])), flush=True)
        sys.exit(3)
    print(json.dumps(dict(check="data", task=task_name, train=len(task.data["train"]["label"]),
                          validation=len(task.data["validation"]["label"]),
                          param_tensors=len(all_params), linear_blocks=len(linear_blocks),
                          probes=len(probes), min_part=min_part,
                          eval_batch_size=cfg["eval_batch_size"],
                          round1_participants=ids)), flush=True)

    with tempfile.TemporaryDirectory(prefix=f"bfic_pre_{task_name}_") as tmp:
        model = BFICModel(task, [parts[i] for i in ids], cfg, CudaDirections,
                          Path(tmp), "bfic_decaytrust", 0)
        t0 = time.monotonic()
        initial = model.evaluate()
        eval_seconds = time.monotonic() - t0
        t0 = time.monotonic()
        record = model.train_round(1, ids)
        train_seconds = time.monotonic() - t0
        peak = torch.cuda.max_memory_allocated() / 2**30
        model.close()
    assert record["train_forwards"] == 100
    digest = record.get("anchor_sampled_digest", record.get("anchor_digest"))
    assert isinstance(digest, str) and len(digest) == 64
    print(json.dumps(dict(check="preflight", task=task_name, passed=True,
                          initial_correct=initial["correct"],
                          initial_loss=initial["loss"],
                          eval_seconds=round(eval_seconds, 2),
                          one_round_seconds=round(train_seconds, 2),
                          estimated_full_round_train_hours=round(
                              train_seconds * ROUNDS / 3600, 2),
                          train_forwards=record["train_forwards"],
                          peak_gib=round(peak, 3),
                          hooks=len(probes), batch_size=cfg["batch_size"],
                          min_part=min_part)), flush=True)


if __name__ == "__main__":
    main()
