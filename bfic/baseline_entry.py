"""Unified entry point for the three external comparison arms."""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from bfic_config import TAG, ROUNDS, build_config


BASELINE_ARMS = ("fedmezo", "fedkseed", "decomfl")


def participants(cfg, number):
    rng = np.random.default_rng([cfg["seed"], number,
                                 cfg.get("client_sampling_rng", 7341)])
    return sorted(rng.choice(cfg["clients"], size=cfg["active"],
                             replace=False).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("task")
    parser.add_argument("arm", choices=BASELINE_ARMS)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()

    root = args.root.resolve()
    here = Path(__file__).resolve().parent
    source = root / "manifests" / "opt_glue_pair_label50c200_20261205"
    out = root / "runs" / TAG / args.task / f"seed-{args.seed}" / args.arm
    out.mkdir(parents=True, exist_ok=True)
    final_path = out / "final.json"
    if final_path.exists():
        previous = json.loads(final_path.read_text())
        if previous.get("complete") and previous.get("rounds_reached") == ROUNDS:
            print(json.dumps(previous), flush=True)
            return

    cfg = build_config(source, args.seed, args.arm, args.task)
    cfg.update(
        models={"opt": cfg["clients"]},
        active=cfg["active"],
        directions=1,
        seed_pool=4096,
        bias_loss_clip=1000.0,
        grad_initial=0.0,
        direction_backend="cuda-philox",
        probe_restore="host-snapshot",
        aggregation="mean_fp32_client_deltas",
    )
    resolved = out / "resolved_config.json"
    if resolved.exists() and json.loads(resolved.read_text()) != cfg:
        raise RuntimeError(f"baseline config mismatch: {resolved}")
    resolved.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")

    source_root = root / "acl_table1"
    model_folder = root / "opt_sst2_v1" / "assets" / "opt"
    upstream_dir = root / "acl_table1" / "DeComFL"
    command = [
        sys.executable,
        "-u",
        str(here / "zo_native.py"),
        str(source_root),
        str(out),
        "opt",
        args.task,
        args.arm,
        "--lr",
        str(cfg["lr"]),
        "--rounds",
        str(ROUNDS),
        "--local-steps",
        str(cfg["local_steps"]),
        "--batch-size",
        str(cfg["batch_size"]),
        "--mu",
        str(cfg["mu"]),
        "--config",
        str(resolved),
        "--model-folder",
        str(model_folder),
        "--upstream-dir",
        str(upstream_dir),
        "--scalar-checkpoint",
        "--probe-restore",
        "host-snapshot",
    ]
    started = time.monotonic()
    subprocess.run(command, check=True, cwd=here)

    db_path = out / "zo_native" / "opt" / args.task / args.arm / str(cfg["lr"]) / "progress.sqlite"
    import sqlite3

    with sqlite3.connect(db_path) as db:
        records = {name: json.loads(value) for name, value in db.execute("SELECT name, value FROM records")}
    packets_by_round = {}
    for name, packet in records.items():
        if not name.startswith("c/"):
            continue
        _, round_text, slot_text = name.split("/", 2)
        packets_by_round.setdefault(int(round_text), {})[int(slot_text)] = packet
    round_numbers = sorted(packets_by_round)
    for number, packets in packets_by_round.items():
        if sorted(packets) != list(range(cfg["active"])):
            raise RuntimeError(f"baseline round {number} has incorrect active slots")
        if any(len(packet.get("slopes", [])) != cfg["local_steps"]
               for packet in packets.values()):
            raise RuntimeError(f"baseline round {number} has incorrect local-step count")
        if any(len(packet.get("batch_indices", [])) != cfg["local_steps"]
               or any(len(batch) != cfg["batch_size"]
                      for batch in packet["batch_indices"])
               for packet in packets.values()):
            raise RuntimeError(f"baseline round {number} has invalid batch schedule")
        clients = [int(packets[slot]["client_id"]) for slot in range(cfg["active"])]
        if len(set(clients)) != cfg["active"]:
            raise RuntimeError(f"baseline round {number} repeats a client")
        if clients != participants(cfg, number):
            raise RuntimeError(f"baseline round {number} has wrong client schedule")
        if "seeds" in packets[0] and any(len(packet["seeds"]) != cfg["local_steps"]
                                          for packet in packets.values()):
            raise RuntimeError(f"baseline round {number} has invalid direction schedule")
    rounds_reached = max(round_numbers, default=0)
    result = records.get("result", {})
    final_validation = records.get(f"e/{ROUNDS}")
    if rounds_reached != ROUNDS or final_validation is None or not result:
        raise RuntimeError(
            f"incomplete baseline {args.task} {args.arm} seed{args.seed}: "
            f"rounds={rounds_reached}, result={bool(result)}, final_eval={final_validation is not None}"
        )
    final = {
        "task": args.task,
        "arm": args.arm,
        "seed": args.seed,
        "rounds_reached": rounds_reached,
        "complete": True,
        "train_forwards": ROUNDS * cfg["active"] * cfg["local_steps"] * 2,
        "eval_forwards": sum(
            math.ceil(v["total"] / cfg["eval_batch_size"])
            for name, v in records.items()
            if name.startswith("e/")
        ),
        "initial": records["e/0"],
        "final_validation": final_validation,
        "best": result.get("best"),
        "best_round": result.get("best_round"),
        "config": cfg,
        "wall_seconds": time.monotonic() - started,
        "peak_gib": None,
        "cpu_peak_mib": None,
        "numerical_anomalies": 0,
        "runtime": {"source": "zo_native.py"},
    }
    final_path.write_text(json.dumps(final, indent=2, sort_keys=True) + "\n")
    print(json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
