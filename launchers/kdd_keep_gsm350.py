"""Keep the paired round-350 LoRA checkpoints without touching active trainers."""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import torch


def verify(stream, seed, arm):
    state = torch.load(stream, map_location="meta", weights_only=True)
    manifest = state["manifest"]
    if (state["round"], manifest["task"], manifest["seed"]) != (350, "gsm8k", seed):
        raise ValueError(f"{arm} seed {seed} has an unexpected checkpoint")
    if 350 not in state["history"] or arm not in manifest["arms"]:
        raise ValueError(f"{arm} seed {seed} has incomplete metadata")


def capture(folder, seed, arm):
    target = folder / "checkpoint-r350.pt"
    if target.exists():
        with target.open("rb") as stream:
            verify(stream, seed, arm)
        return True
    metrics = folder / "metrics.json"
    if not metrics.exists() or "350" not in json.loads(metrics.read_text()):
        return False
    # Hold the same inode even if the trainer publishes a newer checkpoint.
    with (folder / "checkpoint.pt").open("rb") as src:
        verify(src, seed, arm)
        src.seek(0)
        pending = target.with_suffix(".pending")
        with pending.open("wb") as out:
            shutil.copyfileobj(src, out)
        src.seek(0)
        with pending.open("rb") as check:
            if hashlib.file_digest(check, "sha256").digest() != hashlib.file_digest(src, "sha256").digest():
                raise IOError("round-350 checkpoint copy differs")
        os.replace(pending, target)
    print("Verified", seed, arm, target, flush=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    pairs = [(s,a) for s in (1,2) for a in ("fedmezo","step_round_robin")]
    with (root / "logs/keep-gsm350.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        print("Watching four GSM8K checkpoints", flush=True)
        while pairs:
            pairs = [(s,a) for s,a in pairs if not capture(root/"runs/gsm8k"/f"seed-{s}"/a,s,a)]
            if pairs:
                time.sleep(12)
