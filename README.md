# FederatedZO

BFIC-Full is the main algorithm. FedMeZO, FedKSeed and DeComFL use the same training budget as external comparisons.

## Formal protocol

- OPT-1.3B, FP32 full-parameter training
- 20 clients, 5 sampled uniformly without replacement each round
- 500 rounds, batch size 4, 10 local steps per client
- Two training forwards per local step, 50,000 per group
- Learning rate `1e-6`, ZO radius `1e-3`
- Seeds 0, 1 and 2
- SST-2, SST-5, MNLI matched, RTE and QNLI
- `causal_label` scoring for MNLI, RTE and QNLI

## Latest BFIC implementation

The repaired package is in [bfic/](bfic/README.md). The exact runtime source snapshot is in [manifests/opt_glue_pair_label50c200_20261205/](manifests/opt_glue_pair_label50c200_20261205/).

The CUDA/Triton suite passes 59/59 checks. The published snapshot contains a complete SST-2 seed-0 run and a partial RTE seed-0 run stopped after 209 rounds.

[Current BFIC seed-0 results](results/opt-glue/2026-12-11-bfic-fix1-seed0/README.md)

## Repository layout

| Directory | Contents |
| --- | --- |
| `bfic/` | Repaired BFIC training package, tests, preflight and report tools |
| `manifests/` | Exact runtime source snapshot required by the formal scorer |
| `configs/` | Protocol, source configuration, asset hashes and CUDA environment |
| `launchers/` | Shared training, data preparation and verification entry points |
| `docs/` | BFIC method notes, comparison implementation notes and upstream identity |
| `results/` | Compact result snapshots with curves, diagnostics and code identity |
| `patches/` | Lightweight patches still used by the code |

## Reproduce

Prepare an external state root and a Linux CUDA environment.

    uv sync --locked --project configs/desktop_project
    PY="$PWD/configs/desktop_project/.venv/bin/python"
    STATE=/path/to/experiment-state
    mkdir -p "$STATE/manifests" "$STATE/acl_table1" "$STATE/repos"

    git clone https://github.com/ZidongLiu/DeComFL.git "$STATE/repos/DeComFL"
    git -C "$STATE/repos/DeComFL" checkout --detach 7fbab7725ae54c71f64019598da5b9c5d77656d8

    cp -a manifests/opt_glue_pair_label50c200_20261205 "$STATE/manifests/"
    cp -a bfic "$STATE/manifests/bfic_glue_500b4_fix1_20261211"

    "$PY" launchers/acl_table1_autodl_assets.py "$STATE/acl_table1" opt configs/zo_native_fp32.json
    (cd "$STATE" && sha256sum -c "$OLDPWD/configs/acl_table1_inputs.sha256")

Run validation before training.

    cd "$STATE/manifests/bfic_glue_500b4_fix1_20261211"
    "$PY" bfic_tests.py "$STATE"
    "$PY" bfic_multitask_preflight.py "$STATE" sst2
    ./bfic_500b4_run.sh "$STATE" "$PY" sst2 bfic_full 0

The upstream DeComFL commit is fixed at `7fbab7725ae54c71f64019598da5b9c5d77656d8`.
