"""Screen ACL learning rates at round 10 and resume the selected run."""
import argparse
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

PILOT_ROUNDS = (0, 5, 10)
PILOT_END = PILOT_ROUNDS[-1]
CANDIDATES = (1e-6, 5e-6)
RESCUE_LR = 1e-7


def snapshot(db_path):
    if not db_path.is_file():
        return {}
    uri = db_path.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        return {key: json.loads(value) for key, value in db.execute(
            "SELECT name, value FROM records WHERE name = 'result' OR name LIKE 'e/%' OR name LIKE 'u/%'"
        )}


def assess(lr, records, numeric_failure):
    loss = {t: records[f"e/{t}"]["loss"] for t in PILOT_ROUNDS if f"e/{t}" in records}
    audit = {t: records[f"u/{t}"] for t in range(1, PILOT_END+1) if f"u/{t}" in records}
    if numeric_failure:
        return dict(lr=lr, status="unstable", loss=loss, server_updates=audit)
    start, l5, l10 = [loss[t] for t in PILOT_ROUNDS]
    recent = (l5 + l10) / 2
    if start < l5 < l10 and l10 > start * 1.01:
        status = "unstable"
    elif max(l10, recent) <= start * 0.999 and l10 <= l5 + 0.001 * start:
        status = "improved"
    else:
        status = "inspect"
    return dict(lr=lr, status=status, loss=loss, recent_mean=recent, server_updates=audit)


def run_arm(state, bundle, logs, gpu, arm, lr, through, server_rule):
    run_root = state / "runs" / bundle.name / arm
    output = run_root / "zo_native/opt/sst2/ours"
    if server_rule == "eq5_replay":
        output /= server_rule
    db_path = output / str(lr) / "progress.sqlite"
    records = snapshot(db_path)
    pilot_saved = f"e/{PILOT_END}" in records and f"u/{PILOT_END}" in records
    if "result" in records or (through == PILOT_END and pilot_saved):
        return db_path, records, False

    active = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader"], text=True,
    ).strip()
    if active:
        raise RuntimeError(f"{gpu} is occupied")
    upstream = state / "repos/DeComFL"
    if not (upstream / ".git").is_dir():
        upstream = state / "acl_table1/DeComFL"
    cmd = [
        sys.executable, "-u", str(bundle / "zo_native.py"), str(state / "acl_table1"),
        str(run_root), "opt", "sst2", "ours", "--lr", str(lr), "--through-round", str(through),
        "--config", str(bundle / "zo_native_fp32.json"),
        "--model-folder", str(state / "opt_sst2_v1/assets/opt"),
        "--upstream-dir", str(upstream), "--server-rule", server_rule, "--measure-server-updates",
        "--betas", str(bundle / f"zo_native_acl_{arm}_0p9_0p99_betas_50.json"),
    ]
    path = logs / f"opt-sst2-ours-{arm}-{lr}.log"
    print(f"starting {arm} lr={lr} through round {through}", flush=True)
    with path.open("ab") as log:
        start = log.tell()
        worker = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    records = snapshot(db_path)
    if worker.returncode:
        with path.open("rb") as log:
            log.seek(max(start, path.stat().st_size - 8192))
            numeric_failure = b"FloatingPointError:" in log.read()
        if through == PILOT_END and numeric_failure:
            return db_path, records, True
        raise RuntimeError(f"{arm} lr={lr} failed with exit code {worker.returncode}. See {path}.")
    completed = (f"e/{PILOT_END}" in records and f"u/{PILOT_END}" in records
                 if through == PILOT_END else "result" in records)
    if not completed:
        raise RuntimeError(f"Missing checkpoint records at round {through} in {db_path}")
    return db_path, records, False


def main(state, bundle, gpu, server_rule="eq5_replay", pilot_only=False, pilot_lrs=CANDIDATES):
    logs = state / "logs" / bundle.name
    trials = []
    for lr in pilot_lrs:
        _, records, nonfinite = run_arm(state, bundle, logs, gpu, "annealed", lr, PILOT_END,
                                       server_rule)
        trials.append(assess(lr, records, nonfinite))
    if not pilot_only and trials[0]["status"] == "unstable":
        _, records, nonfinite = run_arm(state, bundle, logs, gpu, "annealed", RESCUE_LR, PILOT_END,
                                       server_rule)
        trials.append(assess(RESCUE_LR, records, nonfinite))

    eligible = [trial for trial in trials if trial["status"] == "improved"]
    winner = min(eligible, key=lambda trial: (trial["recent_mean"], trial["lr"]), default=None)
    report = dict(trials=trials, selected_lr=winner["lr"] if winner else None)
    report_stage = logs / "round10-screen.json.tmp"
    report_stage.write_text(json.dumps(report, indent=2) + "\n")
    report_stage.replace(logs / "round10-screen.json")
    for trial in trials:
        print(f'round {PILOT_END} lr={trial["lr"]} {trial["status"]} dev_loss={trial["loss"]}', flush=True)
    if pilot_only:
        return
    if winner is None:
        print("Inspect actual FP32 updates in round10-screen.json before resuming.", flush=True)
        return

    lr = winner["lr"]
    for arm in ("annealed", "fixed"):
        db_path, _, _ = run_arm(state, bundle, logs, gpu, arm, lr, 50, server_rule)
        with (logs / f"opt-sst2-ours-{arm}-{lr}-curve.tsv").open("w") as curve:
            subprocess.run(
                [sys.executable, str(bundle / "zo_native_curve.py"), str(db_path), "--require-final"],
                stdout=curve, check=True,
            )
        print(f"completed {arm} lr={lr} through round 50", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("gpu")
    parser.add_argument("--server-rule", choices=("eq5_replay", "eq6_literal"), default="eq5_replay")
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--pilot-lrs", type=float, nargs=2, default=CANDIDATES)
    args = parser.parse_args()
    if tuple(args.pilot_lrs) != CANDIDATES and not args.pilot_only:
        parser.error("custom learning rates require --pilot-only")
    main(**vars(args))
