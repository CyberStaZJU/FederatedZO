"""Aggregate the isolated BFIC-DecayTrust SST-2 run."""
import csv
import json
import math
import platform
import sqlite3
import sys
from pathlib import Path

import numpy as np

from bfic_config import TAG, SOURCE, TASKS, ARMS, SEEDS, ROUNDS, EVAL_ROUNDS, PARAMETERS


def read_records(db_path):
    db = sqlite3.connect(db_path)
    rows = dict(db.execute("SELECT name, value FROM records"))
    db.close()
    return {k: json.loads(v) for k, v in rows.items()}


def run_records(out, task, arm, cfg):
    """Read either a BFIC round DB or a native-baseline progress DB."""
    rounds_db = out / "rounds.sqlite"
    if rounds_db.exists():
        return read_records(rounds_db), "bfic"
    native_db = (out / "zo_native" / "opt" / task / arm /
                 str(cfg["lr"]) / "progress.sqlite")
    if native_db.exists():
        return read_records(native_db), "native"
    raise FileNotFoundError(f"missing run database under {out}")


def write_csv(path, rows, columns=None):
    columns = columns or sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


FINAL_COLUMNS = ("task", "arm", "seed", "rounds_reached", "complete", "correct",
                 "total", "accuracy", "validation_loss", "initial_correct",
                 "initial_loss", "train_forwards", "eval_forwards",
                 "train_seconds_total", "wall_seconds", "peak_gib",
                 "cpu_peak_mib", "numerical_anomalies")


def main():
    root = Path(sys.argv[1]).resolve()
    here = Path(__file__).resolve().parent
    base = root / "runs" / TAG
    report = base / "report"
    report.mkdir(parents=True, exist_ok=True)

    final_rows, curve_rows, round_rows, resource_rows, diag_rows = [], [], [], [], []
    paired = []
    diagnostics_columns = set()
    per_task = {}
    for task in TASKS:
        per_task[task] = dict(eval_batch_size=None, validation_total=None,
                              train_total=None, client_min=None)
        for seed in SEEDS:
            for arm in ARMS:
                out = base / task / f"seed-{seed}" / arm
                final = json.loads((out / "final.json").read_text())
                cfg = final.get("config") or {}
                records, run_kind = run_records(out, task, arm, cfg)
                manifest = records["manifest"]
                cfg = manifest["config"]
                initial = records.get("initial") or records.get("e/0")
                if initial is None:
                    raise RuntimeError(f"missing initial evaluation under {out}")
                final_validation = final.get("final_validation") or {}
                validation_by_round = {0: initial}
                for number in range(1, ROUNDS + 1):
                    record = records.get(f"r/{number:04d}")
                    if record is None and run_kind == "native":
                        validation = records.get(f"e/{number}")
                        record = {"validation": validation} if validation else None
                    if record is not None and record.get("validation") is not None:
                        validation_by_round[number] = record["validation"]
                per_task[task]["eval_batch_size"] = cfg["eval_batch_size"]
                per_task[task]["validation_total"] = initial["total"]
                # A resumed group's final.json counter only covers the last
                # process; sum per-round records for the true totals.
                group_eval_total = math.ceil(initial["total"] / cfg["eval_batch_size"])
                curve_rows.append(dict(task=task, arm=arm, seed=seed, round=0,
                                       correct=initial["correct"], total=initial["total"],
                                       accuracy=initial["accuracy"], loss=initial["loss"],
                                       train_forwards_cumulative=0))
                train_seconds_total = 0.0
                for number in range(1, ROUNDS + 1):
                    record = records.get(f"r/{number:04d}")
                    if record is None and run_kind == "native":
                        validation = records.get(f"e/{number}")
                        if validation is not None:
                            record = {"validation": validation,
                                      "train_forwards": cfg["active"] * cfg["local_steps"] * 2,
                                      "eval_forwards": math.ceil(
                                          validation["total"] / cfg["eval_batch_size"])}
                    if record is None:
                        continue
                    train_seconds_total += float(record.get("seconds") or 0.0)
                    group_eval_total += record.get("eval_forwards", 0)
                    round_rows.append(dict(
                        task=task, arm=arm, seed=seed, round=number,
                        train_forwards=record["train_forwards"],
                        eval_forwards=record.get("eval_forwards", 0),
                        eval_forwards_total=group_eval_total,
                        seconds=record.get("seconds"),
                        wall_seconds=record.get("wall_seconds"),
                        peak_gib=record.get("peak_gib"),
                        cpu_peak_mib=record.get("cpu_peak_mib"),
                        anchor_sampled_digest=str(
                            record.get("anchor_sampled_digest",
                                       record.get("anchor_digest", "")))[:16],
                        state_sha256=str(record.get("state_sha256", ""))[:16],
                    ))
                    if record.get("validation") is not None:
                        v = record["validation"]
                        curve_rows.append(dict(task=task, arm=arm, seed=seed,
                                               round=number, correct=v["correct"],
                                               total=v["total"], accuracy=v["accuracy"],
                                               loss=v["loss"],
                    train_forwards_cumulative=number * 100))
                final_rows.append(dict(
                    task=task, arm=arm, seed=seed,
                    rounds_reached=final["rounds_reached"],
                    complete=final["complete"],
                    correct=final_validation.get("correct"),
                    total=final_validation.get("total"),
                    accuracy=final_validation.get("accuracy"),
                    validation_loss=final_validation.get("loss"),
                    initial_correct=initial["correct"], initial_loss=initial["loss"],
                    train_forwards=final["train_forwards"],
                    eval_forwards=group_eval_total,
                    train_seconds_total=round(train_seconds_total, 3),
                    wall_seconds=final.get("wall_seconds"),
                    peak_gib=final.get("peak_gib"), cpu_peak_mib=final.get("cpu_peak_mib"),
                    numerical_anomalies=final.get("numerical_anomalies", 0),
                ))
                timing = final.get("timing", {})
                resource_rows.append(dict(
                    task=task, arm=arm, seed=seed,
                    wall_seconds=final.get("wall_seconds"),
                    train_seconds_total=round(train_seconds_total, 3),
                    peak_gib=final.get("peak_gib"), cpu_peak_mib=final.get("cpu_peak_mib"),
                    train_forwards=final["train_forwards"],
                    eval_forwards=group_eval_total,
                    scoring_seconds=timing.get("scoring", 0.0),
                    sketch_seconds=timing.get("sketch", 0.0),
                    combine_seconds=timing.get("combine", 0.0),
                    restore_seconds=timing.get("restore", 0.0),
                    gpu=final.get("runtime", {}).get("gpu"),
                    torch=final.get("runtime", {}).get("torch"),
                    cuda=final.get("runtime", {}).get("cuda"),
                    triton=final.get("runtime", {}).get("triton"),
                ))
                diagnostics_path = out / "diagnostics.jsonl"
                if diagnostics_path.exists():
                    with diagnostics_path.open() as handle:
                        for line in handle:
                            row = json.loads(line)
                            row.setdefault("task", task)
                            row.setdefault("arm", arm)
                            row.setdefault("seed", seed)
                            validation = validation_by_round.get(row.get("round"))
                            if validation is not None:
                                row.setdefault("validation_correct", validation["correct"])
                                row.setdefault("validation_total", validation["total"])
                                row.setdefault("validation_accuracy", validation["accuracy"])
                                row.setdefault("validation_loss", validation["loss"])
                            diag_rows.append(row)
                            diagnostics_columns.update(row.keys())

    by_key = {(r["task"], r["arm"], r["seed"]): r for r in final_rows}
    for task in TASKS:
        for seed in SEEDS:
            decay = by_key.get((task, "bfic_decaytrust", seed))
            thap = by_key.get((task, "bfic_thap_full", seed))
            if decay is not None and thap is not None:
                paired.append(dict(
                    task=task, seed=seed,
                    comparison="bfic_decaytrust - bfic_thap_full",
                    accuracy_diff=decay["accuracy"] - thap["accuracy"],
                    correct_diff=decay["correct"] - thap["correct"],
                    loss_diff=decay["validation_loss"] - thap["validation_loss"],
                ))

    write_csv(report / "final.csv", final_rows, columns=FINAL_COLUMNS)
    write_csv(report / "curves.csv", curve_rows)
    write_csv(report / "rounds.csv", round_rows)
    write_csv(report / "resource_usage.csv", resource_rows)
    write_csv(report / "paired_differences.csv", paired)
    write_csv(report / "bfic_diagnostics.csv", diag_rows,
              columns=sorted(diagnostics_columns))

    sample_out = base / TASKS[0] / "seed-0" / ARMS[0]
    sample_final = json.loads((sample_out / "final.json").read_text())
    sample_records, _ = run_records(sample_out, TASKS[0], ARMS[0],
                                     sample_final.get("config", {}))
    sample_cfg = sample_records["manifest"]["config"]
    protocol = dict(
        name="BFIC-GLUE-500b4", tag=TAG,
        baseline="20c5a500 five-task matrix (batch 4, 500 rounds, lr 1e-6)",
        historical_lr_reference="20c5a500 five-task matrix: lr=1e-6, mu=1e-3 for all tasks",
        tasks=list(TASKS), arms=list(ARMS), seeds=list(SEEDS),
        froze_parameters=False, parameter_count=PARAMETERS,
        weight_dtype="fp32", probe_dtype="fp32",
        formal=sample_cfg, per_task=per_task,
        eval_rounds=list(EVAL_ROUNDS),
        train_forwards_per_round=100, train_forwards_per_group=50000,
        train_forwards_total=len(TASKS) * len(ARMS) * len(SEEDS) * 50000,
        eval_forwards_recorded_separately=True,
        model_forward_rule="exactly 2 per local step, none for candidate scoring",
    )
    (report / "protocol.json").write_text(json.dumps(protocol, indent=2, allow_nan=False))

    import hashlib
    identity = dict(
        tag=TAG,
        upstream_commit=sample_cfg["upstream"],
        code={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(here.glob("*.py"))},
        entry_files={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(here.glob("*.sh"))},
        source_manifest=f"{SOURCE}/SHA256SUMS",
        python=platform.python_version(), platform=platform.platform(),
        per_run_manifests={f"{task}/{arm}/seed{seed}":
                           run_records(base / task / f"seed-{seed}" / arm,
                                       task, arm,
                                       json.loads((base / task / f"seed-{seed}" /
                                                   arm / "final.json").read_text())
                                       .get("config", {}))[0]["manifest"]["code"]
                           for task in TASKS for seed in SEEDS for arm in ARMS},
    )
    (report / "code_identity.json").write_text(json.dumps(identity, indent=2))

    per_arm = {f"{task}/{arm}": float(np.mean([r["accuracy"] for r in final_rows
               if r["task"] == task and r["arm"] == arm])) for task in TASKS for arm in ARMS}
    summary = dict(
        tasks=list(TASKS), groups=len(final_rows),
        complete=sum(1 for r in final_rows if r["complete"]),
        total_train_forwards=sum(r["train_forwards"] for r in final_rows),
        total_eval_forwards=sum(r["eval_forwards"] for r in final_rows),
        diagnostics_rows=len(diag_rows),
        mean_accuracy=per_arm,
        mean_loss={f"{task}/{arm}": float(np.mean([r["validation_loss"] for r in final_rows
                   if r["task"] == task and r["arm"] == arm]))
                   for task in TASKS for arm in ARMS},
    )
    (report / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
