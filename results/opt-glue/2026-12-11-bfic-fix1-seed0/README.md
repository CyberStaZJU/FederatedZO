# BFIC-Full fix1 seed 0 snapshot

This page records the repaired BFIC-Full implementation on OPT-1.3B. The experiment was stopped after publishing the current snapshot.

## Status

| Task | Status | Rounds | Latest validation | Validation loss |
| --- | --- | ---: | ---: | ---: |
| SST-2 | complete | 500/500 | 720/872 (82.57%) | 0.403555 |
| RTE | partial, stopped by request | 209/500 | 156/277 (56.32%) at round 200 | 0.688198 |

The RTE number is a partial snapshot and must not be interpreted as a final result. SST-2 used exactly 50,000 training forwards, 294 evaluation forwards, and recorded zero numerical anomalies. RTE used 20,900 training forwards before the requested stop.

## Repair identity

- `acl_table1_tasks.py`: `bcc3c9e2a83c6161b3c43ceafdea82c1640524b862531fe6c667c7a331d5ae0e`
- source config: `f19eee2dfb0e360b482e843fcf257c2e73416035314b77e9bac3f4d88a474d14`
- BFIC `bfic_model.py`: `4443369a906aed1d0b7fc540414062fb853e1c8520fc863f265b872b8b5cb274`
- BFIC `bfic_state.py`: `32af7c7c3c78f25ec7898729fd55a2c9dc212925ea7df111e5bfc26bced52df4`
- BFIC `bfic_tests.py`: `4a050fb682a91444c4e7c3c9b905f43dd851df85de87f04ccb9d47540a4c48e4`

The completed CUDA/Triton integration suite passed 59/59 checks. Both databases passed `PRAGMA integrity_check`.

The implementation fixes include mixed-direction descent scoring, additive functional features with one shared scale, prediction and RLS updates on the same mixed direction, fixed-period audits, covariance variance synchronization, absolute-correlation eviction, predictor gating and random fallback.

## Files

- `summary.csv`: one row per run and stop status
- `curves.csv`: all validation points
- `rounds.csv`: per-round budget, digests and resource usage
- `diagnostics_summary.csv`: per-round BFIC diagnostics derived from step records
- `protocol.json`: resolved protocol and checks
- `code_identity.json`: run manifests, source and code hashes
- `snapshots/`: complete SST-2 final and partial RTE stop snapshot
- `fig_results.svg`: validation curves
