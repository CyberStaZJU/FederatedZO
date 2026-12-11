"""BFIC-GLUE-500b4 formal entry point.

45 runs: fedmezo / bfic_full / bfic_random x seed 0,1,2 x five GLUE tasks
(SST-2, SST-5, MNLI matched, RTE, QNLI). Each is exactly 500 rounds,
5-of-20 clients, 10 local steps, batch 4, 2 forwards per step
=> 50,000 training batch forwards per group. Protocol scalars are the
historical 20c5a500 matrix values, unchanged. No short-course selector
exists here. Usage: bfic_entry.py <root> <task> <arm> <seed>.
"""
import argparse
import fcntl
import hashlib
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path

import networkx
import numpy as np
import torch
import triton

from bfic_config import (TAG, SOURCE, ARMS, TASKS, SEEDS, ROUNDS, EVAL_EVERY,
                         PARAMETERS, EVAL_ROUNDS, build_config)


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def participants(cfg, number):
    rng = np.random.default_rng([cfg["seed"], number, cfg["client_sampling_rng"]])
    return sorted(rng.choice(cfg["clients"], size=cfg["active"], replace=False).tolist())


def verify_record(record, cfg, ids, parts, number):
    expected_forwards = cfg["active"] * cfg["local_steps"] * 2
    if record["round"] != number or record["train_forwards"] != expected_forwards:
        raise RuntimeError(f"incorrect round or forward budget at {number}")
    clients = record["clients"]
    if len(clients) != cfg["active"]:
        raise RuntimeError("incorrect number of active clients")
    for slot, client in enumerate(clients):
        steps = client["steps"]
        if len(steps) != cfg["local_steps"]:
            raise RuntimeError("incorrect number of local steps")
        rng = np.random.default_rng([cfg["seed"], number, slot, 529])
        batches = [rng.choice(parts[slot], cfg["batch_size"], replace=False).tolist()
                   for _ in steps]
        planned = (np.random.default_rng([cfg["seed"], number, slot, 161])
                   .integers(0, 10**9, size=cfg["local_steps"]).tolist())
        if batches != [step["batch_indices"] for step in steps]:
            raise RuntimeError(f"batch schedule mismatch at round {number}")
        if planned != [step["seed"] for step in steps]:
            raise RuntimeError(f"direction schedule mismatch at round {number}")
        for step in steps:
            if step.get("forwards", 2) != 2:
                raise RuntimeError("each local step must use exactly two forwards")
    if [c["client"] for c in clients] != list(range(cfg["active"])):
        raise RuntimeError("unexpected local client order")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    begin = time.monotonic()
    root = args.root.resolve()
    here = Path(__file__).resolve().parent
    source = root / "manifests" / SOURCE
    subprocess.run(["sha256sum", "-c", "--status", "SHA256SUMS"], cwd=source, check=True)
    sys.path.insert(0, str(source))
    from acl_table1_tasks import Task, client_partition
    from zo_cuda_directions import CudaDirections
    from zo_native_shared import database, read, save
    from opt_sst2_fedmezo_10c500 import FedMeZO

    cfg = build_config(source, args.seed, args.arm, args.task)
    revision = subprocess.check_output(
        ["git", "-C", str(root / "acl_table1/DeComFL"), "rev-parse", "HEAD"],
        text=True).strip()
    if revision != cfg["upstream"]:
        raise RuntimeError("upstream revision mismatch")
    assets = dict(cfg["data_sha256"])
    assets["opt_sst2_v1/assets/opt/pytorch_model.bin"] = cfg["opt_weights_sha256"]
    for name, expected in assets.items():
        if sha256(root / name) != expected:
            raise RuntimeError(f"unexpected asset: {name}")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one CUDA GPU must be assigned")
    if torch.ones(1, device="cuda").item() != 1:
        raise RuntimeError("CUDA device preflight failed")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    out = root / "runs" / TAG / args.task / f"seed-{args.seed}" / args.arm
    out.mkdir(parents=True, exist_ok=True)
    log_dir = root / "logs" / TAG
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{args.task}_{args.arm}_seed{args.seed}.jsonl"
    diagnostics_path = out / "diagnostics.jsonl"

    with (out / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with database(out / "rounds.sqlite") as db:
            task = Task(root / "acl_table1", args.task, cfg["model"], cfg)
            if task.flat.numel() != PARAMETERS or task.flat.dtype != torch.float32:
                raise RuntimeError("incorrect model parameter count or dtype")
            parts = client_partition(task.data["train"]["label"], cfg["clients"],
                                     cfg["alpha"], cfg["seed"])
            if len(parts) != cfg["clients"] or any(len(p) < cfg["batch_size"] for p in parts):
                raise RuntimeError("invalid client partitions")
            if args.arm == "fedmezo":
                model = FedMeZO(task, [parts[i] for i in participants(cfg, 1)], cfg)
            else:
                from bfic_model import BFICModel
                model = BFICModel(task, [parts[i] for i in participants(cfg, 1)],
                                  cfg, CudaDirections, out, args.arm, args.seed)

            manifest = dict(
                arm=args.arm, seed=args.seed, task=args.task,
                config=cfg, parameter_count=PARAMETERS,
                source=SOURCE, source_config=sha256(source / "opt_glue_clients200.json"),
                code={p.name: sha256(p) for p in sorted(here.glob("*.py"))},
                entry=sha256(here / Path(__file__).name),
                source_code={p.name: sha256(p) for p in sorted(source.glob("*.py"))},
                train_examples_per_client=[len(p) for p in parts],
                eval_rounds=list(EVAL_ROUNDS),
            )
            runtime = dict(torch=str(torch.__version__), triton=triton.__version__,
                           numpy=np.__version__, networkx=networkx.__version__,
                           cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
            runtime_key = hashlib.sha256(json.dumps(runtime, sort_keys=True).encode()).hexdigest()
            previous = read(db, "manifest")
            has_training = any(name.startswith("r/") for name, in db.execute(
                "SELECT name FROM records"))
            if previous is not None and previous != manifest:
                if has_training:
                    raise RuntimeError("checkpoint manifest mismatch")
                # No training round exists yet: a failed cold start may refresh
                # its code identity without discarding any produced result.
                db.execute("DELETE FROM records WHERE name='manifest'")
                db.commit()
            if previous is None or previous != manifest:
                save(db, "manifest", manifest)
            if read(db, f"runtime/{runtime_key}") is None:
                save(db, f"runtime/{runtime_key}", runtime)

            rounds = [name for name, in db.execute(
                "SELECT name FROM records WHERE name LIKE 'r/%' ORDER BY name")]
            for number, key in enumerate(rounds, 1):
                if key != f"r/{number:04d}":
                    raise RuntimeError(f"checkpoint discontinuity at {key}")
                record = read(db, key)
                ids = participants(cfg, number)
                active_parts = [parts[cid] for cid in ids]
                model.parts = active_parts
                verify_record(record, cfg, ids, active_parts, number)
                if args.arm == "fedmezo":
                    model.replay(record)
                else:
                    model.replay(record, number)
                if number % 25 == 0:
                    print(json.dumps(dict(replay_verified=number)), flush=True)

            if read(db, "initial") is None:
                save(db, "initial", model.evaluate())
            print(json.dumps(dict(replayed=len(rounds), gpu=runtime["gpu"],
                                  initial=read(db, "initial"))), flush=True)

            eval_forwards_total = 0
            for number in range(len(rounds) + 1, ROUNDS + 1):
                start = time.monotonic()
                ids = participants(cfg, number)
                active_parts = [parts[cid] for cid in ids]
                model.parts = active_parts
                if args.arm == "fedmezo":
                    record = model.train_round(number)
                else:
                    record = model.train_round(number, ids)
                for client, cid in zip(record["clients"], ids, strict=True):
                    client["client_id"] = int(cid)
                verify_record(record, cfg, ids, active_parts, number)
                eval_this = 0
                if number == 1 or number % EVAL_EVERY == 0 or number == ROUNDS:
                    record["validation"] = model.evaluate()
                    eval_this = math.ceil(len(task.data["validation"]["label"])
                                          / cfg["eval_batch_size"])
                    eval_forwards_total += eval_this
                record["eval_forwards"] = eval_this
                record["eval_forwards_total"] = eval_forwards_total
                record["runtime"] = runtime_key
                record["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
                record["cpu_peak_mib"] = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                          / 1024.0)
                record["wall_seconds"] = time.monotonic() - start
                if args.arm != "fedmezo":
                    record["state_sha256"] = model.save_states(number)
                    rows = model.take_diagnostics()
                    with diagnostics_path.open("a") as handle:
                        for row in rows:
                            handle.write(json.dumps(row, allow_nan=False) + "\n")
                save(db, f"r/{number:04d}", record)
                summary = {k: v for k, v in record.items() if k != "clients"}
                with log_path.open("a") as handle:
                    handle.write(json.dumps(summary, allow_nan=False) + "\n")
                print(json.dumps(summary, allow_nan=False), flush=True)

            completed = len(list(db.execute(
                "SELECT name FROM records WHERE name LIKE 'r/%'")))
            final = dict(
                arm=args.arm, seed=args.seed, task=args.task,
                rounds_reached=completed,
                complete=completed == ROUNDS,
                train_forwards=ROUNDS * cfg["active"] * cfg["local_steps"] * 2,
                eval_forwards=eval_forwards_total,
                initial=read(db, "initial"),
                final_validation=read(db, f"r/{ROUNDS:04d}").get("validation"),
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                cpu_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                wall_seconds=time.monotonic() - begin,
                runtime=runtime,
            )
            if args.arm != "fedmezo":
                final["timing"] = dict(model.timing)
                final["numerical_anomalies"] = model.anomalies
                model.close()
            (out / "final.json").write_text(json.dumps(final, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
