# BFIC-THAP v2 SST-2 seed 0

This snapshot records the completed BFIC-THAP v2 run on SST-2 seed 0. THAP v2 is the `bfic_thap_full` runtime arm.

## Status

| Task | Status | Rounds | Final validation | Validation loss |
| --- | --- | ---: | ---: | ---: |
| SST-2 | complete | 500/500 | 693/872 (79.47%) | 0.428090 |

The run used 50,000 training forwards and 294 evaluation forwards. SQLite `quick_check` passed, all 500 round rows were contiguous, every round contained 5 clients and 10 local steps per client, and no numerical anomaly was recorded.

| Round | Accuracy | Validation loss |
| ---: | ---: | ---: |
| 0 | 54.70% | 1.059942 |
| 1 | 55.28% | 1.038566 |
| 50 | 79.59% | 0.423563 |
| 100 | 86.93% | 0.311480 |
| 200 | 89.91% | 0.272542 |
| 225 | **90.48%** | 0.264111 |
| 250 | 89.33% | 0.285405 |
| 500 | 79.47% | 0.428090 |

The curve peaked at round 225 and then retraced through the later rounds. The external comparisons under the same 20-client/5-active, batch-4, 500-round forward budget ended seed 0 at FedMeZO 89.11%, FedKSeed 90.02% and DeComFL 90.37%. BFIC-fix1 seed 0 ended at 82.57%.

This is one seed and directly diagnoses the late-training retracement. It does not establish a cross-seed ranking, and no later formal runs were started.

## Identity

- GitHub baseline commit: `776a6d01931b413eab59febd3b9170a131b76e54`
- Upstream DeComFL commit: `7fbab7725ae54c71f64019598da5b9c5d77656d8`
- Run tag: `bfic_glue_500b4_thap_v2_main_20261212`
- Source manifest: `opt_glue_pair_label50c200_20261205`
- GPU runtime: PyTorch `2.9.1+cu128`, CUDA `12.8`, RTX 5090 D

## Files

- `summary.csv`: completion, training-forward budget and final metrics
- `curves.csv`: all SST-2 validation points for THAP v2
- `comparison_seed0.csv`: THAP v2, BFIC-fix1 and the three budget-aligned external methods
- `fig_sst2_round_acc_seed0.png`: round-accuracy comparison
- `protocol.json`: resolved protocol and integrity checks
- `code_identity.json`: source and code hashes
- `snapshots/sst2_seed0_bfic_thap_full.json`: final run snapshot
- `SHA256SUMS`: checksums for every file in this snapshot
