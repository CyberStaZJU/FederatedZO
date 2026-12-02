"""Read persisted validation points without opening the training DB for writes."""
import argparse
import json
import sqlite3
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--require-final", action="store_true")
    args = parser.parse_args()
    uri = args.database.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True, timeout=15) as connection:
        rows = dict(connection.execute(
            "SELECT name, value FROM records WHERE name IN ('manifest', 'result') OR name LIKE 'e/%'"
        ))
    identity = json.loads(rows["manifest"])
    cfg = identity["config"]
    points = sorted((int(name[2:]), json.loads(value)) for name, value in rows.items()
                    if name.startswith("e/"))
    rounds = cfg["rounds"]
    if args.require_final:
        planned = sorted({0, rounds, *range(cfg["eval_every"], rounds + 1, cfg["eval_every"])})
        if "result" not in rows or [t for t, _ in points] != planned:
            raise SystemExit("missing training completion record or evaluation points")
    if not points:
        raise SystemExit("no evaluation points yet")
    print(f'{identity["model"]} {identity["task"]} {identity["method"]} seed={cfg["seed"]}')
    print("round\tcorrect\ttotal\taccuracy\tcross_entropy")
    for t, metric in points:
        print(f'{t}\t{metric["correct"]}\t{metric["total"]}\t'
              f'{metric["accuracy"]:.8f}\t{metric["loss"]:.8f}')
    best_accuracy = max(points, key=lambda point: point[1]["correct"])
    best_loss = min(points, key=lambda point: point[1]["loss"])
    print("best_accuracy_round", best_accuracy[0], "best_loss_round", best_loss[0])
    last_round, last = points[-1]
    for earlier, metric in points[-4:-1]:
        print(f"change_{earlier}_to_{last_round}",
              f'correct={last["correct"] - metric["correct"]:+d}',
              f'cross_entropy={last["loss"] - metric["loss"]:+.8f}')


if __name__ == "__main__":
    main()
