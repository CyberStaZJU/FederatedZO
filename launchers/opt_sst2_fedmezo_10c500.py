"""Full-participation FedMeZO on SST-2 with sequential local steps and exact probes."""

import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F
import triton

from acl_table1_tasks import Task, client_partition
from zo_cuda_directions import CudaDirections
from zo_native_shared import database, read, save


TAG = "opt_sst2_fedmezo_10c500_20261205"
HERE = Path(__file__).resolve().parent
PARAMETERS = 1_315_758_080


class FedMeZO:
    def __init__(self, task, parts, config):
        self.task = task
        self.parts = parts
        self.config = config
        self.weights = task.flat
        self.server = self.weights.clone()
        self.step_anchor = torch.empty_like(self.weights)
        self.sum_delta = torch.empty_like(self.weights)
        self.noise = CudaDirections(self.weights.numel(), self.weights.dtype, self.weights.device)

    def update(self, seed, slope):
        self.noise.apply(self.weights, [(seed, -self.config["lr"] * slope)])

    def collect_client_delta(self):
        # Once the client finishes, its probe buffer can hold its net delta.
        self.step_anchor.copy_(self.weights).sub_(self.server)
        self.sum_delta.add_(self.step_anchor)

    def aggregate(self):
        self.server.add_(self.sum_delta, alpha=1 / len(self.parts))

    def train_round(self, round_number):
        cfg = self.config
        n_steps = cfg["local_steps"]
        self.sum_delta.zero_()
        clients = []
        num_forwards = 0
        start = time.monotonic()
        for client, part in enumerate(self.parts):
            batch_rng = np.random.default_rng([cfg["seed"], round_number, client, 529])
            direction_rng = np.random.default_rng([cfg["seed"], round_number, client, 161])
            seeds = direction_rng.integers(0, 10**9, size=n_steps).tolist()
            self.weights.copy_(self.server)
            steps = []
            for seed in seeds:
                indices = batch_rng.choice(part, cfg["batch_size"], replace=False).tolist()
                inputs, labels = self.task.batch("train", indices)
                self.step_anchor.copy_(self.weights)
                losses = []
                for sign in (1, -1):
                    self.weights.copy_(self.step_anchor)
                    self.noise.apply(self.weights, [(seed, sign * cfg["mu"])])
                    logits = self.task.scores(inputs)
                    losses.append(F.cross_entropy(logits, labels).item())
                    num_forwards += 1
                slope = (losses[0] - losses[1]) / (2 * cfg["mu"])
                if not math.isfinite(slope):
                    raise FloatingPointError(f"nonfinite slope at round {round_number}, client {client}")
                self.weights.copy_(self.step_anchor)
                self.update(seed, slope)
                steps.append(dict(seed=seed, slope=slope, batch_indices=indices))
            clients.append(dict(client=client, steps=steps))
            self.collect_client_delta()
        self.aggregate()
        assert num_forwards == len(self.parts) * n_steps * 2
        return dict(round=round_number, clients=clients, train_forwards=num_forwards,
                    seconds=time.monotonic()-start, anchor_digest=self.digest())

    def digest(self):
        sample = self.server[::10007]
        if not torch.isfinite(sample).all().item():
            raise FloatingPointError("nonfinite sampled server weights")
        return hashlib.sha256(sample.contiguous().cpu().numpy().tobytes()).hexdigest()

    def replay(self, record):
        self.sum_delta.zero_()
        for client in record["clients"]:
            self.weights.copy_(self.server)
            for step in client["steps"]:
                self.update(step["seed"], step["slope"])
            self.collect_client_delta()
        self.aggregate()
        if self.digest() != record["anchor_digest"]:
            raise RuntimeError(f"checkpoint replay mismatch at round {record['round']}")

    def evaluate(self):
        self.weights.copy_(self.server)
        result = self.task.evaluate(self.config["eval_batch_size"])
        if not math.isfinite(result["loss"]):
            raise FloatingPointError("nonfinite validation loss")
        return result


@torch.inference_mode()
def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--max-seconds", type=float, default=0)
    parser.add_argument("--until", type=int)
    args = parser.parse_args()
    config_path = HERE / "opt_sst2_fedmezo_10c500.json"
    cfg = json.loads(config_path.read_text())
    until = args.until if args.until is not None else cfg["rounds"]
    if not 1 <= until <= cfg["rounds"] or args.max_seconds < 0:
        parser.error("invalid training limits")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one allocated CUDA GPU is required")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    root = args.root.resolve()
    task_root = root / "acl_table1"
    upstream = subprocess.check_output(
        ["git", "-C", str(task_root/"DeComFL"), "rev-parse", "HEAD"], text=True).strip()
    if upstream != cfg["upstream"]:
        raise RuntimeError("upstream revision mismatch")
    output = root / "runs" / TAG
    output.mkdir(parents=True, exist_ok=True)
    with (output/"writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = database(output/"rounds.sqlite")
        task = Task(task_root, "sst2", "opt", cfg)
        assert task.flat.numel() == PARAMETERS
        assert task.flat.dtype == torch.float32
        parts = client_partition(task.data["train"]["label"], cfg["clients"], cfg["alpha"], cfg["seed"])
        assert len(parts) == cfg["active"] == 10
        model = FedMeZO(task, parts, cfg)

        manifest = dict(config=cfg, parameter_count=PARAMETERS, code={
            file.name: hashlib.sha256(file.read_bytes()).hexdigest()
            for file in sorted(HERE.glob("*.py"))
        }, torch=str(torch.__version__), triton=triton.__version__, numpy=np.__version__,
            cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
            train_examples_per_client=[len(part) for part in parts])
        if read(db, "manifest") is None:
            save(db, "manifest", manifest)
        elif read(db, "manifest") != manifest:
            raise RuntimeError("checkpoint manifest mismatch")
        if read(db, "initial") is None:
            save(db, "initial", model.evaluate())
        print(json.dumps(dict(initial=read(db, "initial"), gpu=manifest["gpu"])), flush=True)
        carried_rounds = [row[0] for row in db.execute(
            "SELECT name FROM records WHERE name LIKE 'r/%' ORDER BY name")]
        for t, key in enumerate(carried_rounds, 1):
            record = read(db, key)
            assert key == f"r/{t:04d}" and record["train_forwards"] == 200
            model.replay(record)
        if carried_rounds:
            print(f"Restored {len(carried_rounds)} rounds from the scalar checkpoint", flush=True)
        for t in range(len(carried_rounds)+1, until+1):
            record = model.train_round(t)
            if t == 1 or t % cfg["eval_every"] == 0 or t == cfg["rounds"]:
                record["validation"] = model.evaluate()
            record["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
            save(db, f"r/{t:04d}", record)
            print(json.dumps({k: v for k, v in record.items() if k != "clients"}, allow_nan=False),
                  flush=True)
            if args.max_seconds and time.monotonic()-start >= args.max_seconds:
                break


if __name__ == "__main__":
    main()
