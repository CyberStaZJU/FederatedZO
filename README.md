# FederatedZO

BFIC-THAP v2 is the main algorithm. FedMeZO, FedKSeed and DeComFL are external comparisons under the same training-forward budget. `BFIC-THAP v2`, `THAP v2` and the runtime arm `bfic_thap_full` name the same implementation.

## Formal protocol

- OPT-1.3B, FP32 full-parameter training
- 20 clients, 5 selected uniformly without replacement each round
- 500 rounds, batch size 4, 10 local steps per selected client
- Two training forwards per local step, 50,000 per group
- Learning rate `1e-6`, ZO radius `1e-3`
- Seeds 0, 1 and 2
- SST-2, SST-5, MNLI matched, RTE and QNLI
- `causal_label` scoring for MNLI, RTE and QNLI

## BFIC-THAP v2

The canonical implementation is in [bfic/](bfic/README.md). It separates history trust, identification need and innovation skill, updates the residual predictor only from prequential evidence, schedules history-only audits on a fixed grid, and opens candidate greedy search only after random exploration shows stable incremental predictive value. Every local step retains exactly two complete model forwards.

Method details and implementation changes are in [docs/bfic.md](docs/bfic.md) and [bfic/THAP_DIFF.md](bfic/THAP_DIFF.md). The exact runtime source manifest remains under [manifests/opt_glue_pair_label50c200_20261205/](manifests/opt_glue_pair_label50c200_20261205/).

## Results

The current compact snapshot is [BFIC-THAP v2 SST-2 seed 0](results/opt-glue/2026-12-12-bfic-thap-v2-sst2-seed0/README.md). The run completed 500 rounds and 50,000 training forwards. Validation accuracy peaked at 90.48% at round 225 and was 79.47% at round 500.

The previous [BFIC-fix1 snapshot](results/opt-glue/2026-12-11-bfic-fix1-seed0/README.md) remains available as historical evidence. Its source is recoverable from Git history.

## Repository layout

| Directory | Contents |
| --- | --- |
| `bfic/` | BFIC-THAP v2 training package, dispatcher, baselines, tests and preflight tools |
| `manifests/` | Exact historical task scorer and runtime dependencies |
| `configs/` | THAP protocol, source configuration, asset hashes and CUDA environment |
| `launchers/` | Shared data preparation, baseline and verification entry points |
| `docs/` | Method notes and upstream identity |
| `results/` | Compact curves, metrics, protocol and code identity snapshots |
| `patches/` | Lightweight upstream compatibility patches |

## Reproduce

Prepare an external state root and a Linux CUDA environment.

```bash
uv sync --locked --project configs/desktop_project
PY="$PWD/configs/desktop_project/.venv/bin/python"
STATE=/path/to/experiment-state
mkdir -p "$STATE/manifests" "$STATE/acl_table1" "$STATE/repos"

git clone https://github.com/ZidongLiu/DeComFL.git "$STATE/repos/DeComFL"
git -C "$STATE/repos/DeComFL" checkout --detach 7fbab7725ae54c71f64019598da5b9c5d77656d8

cp -a manifests/opt_glue_pair_label50c200_20261205 "$STATE/manifests/"
cp -a bfic "$STATE/manifests/bfic_glue_500b4_thap_v2_main_20261212"
```

Run validation before training.

```bash
cd "$STATE/manifests/bfic_glue_500b4_thap_v2_main_20261212"
"$PY" bfic_tests.py "$STATE"
"$PY" bfic_multitask_preflight.py "$STATE" sst2
./bfic_500b4_run.sh "$STATE" "$PY" sst2 bfic_thap_full 0
```

The upstream DeComFL commit is fixed at `7fbab7725ae54c71f64019598da5b9c5d77656d8`.
