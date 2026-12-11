# BFIC implementation

BFIC means Blockwise Functional-Innovation Codebook. This directory contains the repaired BFIC-Full trainer for full-parameter, synchronous federated zeroth-order fine-tuning of OPT-1.3B.

The run keeps exactly two model forwards per local step. Candidate scoring uses no model forward.

## Repair scope

The `fix1` implementation includes the following changes.

- Candidate selection scores the complete mixed direction `q_t` with the sign-invariant descent proxy `s_hat(q_t)^2 - kappa * sd(q_t)^2`.
- Functional features are linear and additive. All candidates and stored history rows use one shared scalar scaling.
- The ridge/RLS predictor first predicts the mixed-direction measurement, then records the residual for that same measurement.
- Fixed-period audits remain active throughout training. Anomaly-triggered audits are separate.
- Process noise drift updates both the covariance matrix and the stored code variances.
- Eviction redundancy uses absolute correlation.
- Predictor quality gates history reuse and greedy selection. Poor prediction falls back to one random two-sided probe.
- New codes require sufficient innovation, bounded redundancy and a minimum lifetime.

## Validation

The CUDA/Triton integration suite passes 59 checks. It covers direction replay, forward budget, additive features, paired prediction residuals, fixed-period audit, covariance synchronization, predictor gating and fallback behavior.

The real OPT-1.3B preflight used 100 training forwards per round.

| Task | Initial validation | One training round | Peak GPU memory |
| --- | ---: | ---: | ---: |
| SST-2 | 477/872 | 7.71 s | 19.976 GiB |
| RTE | 148/277 | 9.49 s | 19.736 GiB |
| QNLI | 2727/5463 | 8.65 s | 19.736 GiB |

## Runtime source

The formal sentence-pair scorer is the historical `causal_label` path in `manifests/opt_glue_pair_label50c200_20261205/`. It excludes padding and scores from the final non-padding token. The source directory also pins the exact configuration, FedMeZO baseline class, CUDA direction kernel and checkpoint helper used by this run.

## Current snapshot

The [seed-0 result snapshot](../results/opt-glue/2026-12-11-bfic-fix1-seed0/README.md) contains a complete SST-2 run and a partial RTE run stopped at round 209. RTE is explicitly marked partial.

## Run

Copy `bfic/` and `manifests/opt_glue_pair_label50c200_20261205/` into the experiment state root, then run

    python bfic_tests.py <state_root>
    python bfic_multitask_preflight.py <state_root> <task>
    ./bfic_500b4_run.sh <state_root> <python> <task> <arm> <seed>

The state root must contain the OPT weights and five task data directories described by `bfic_config.py`.
