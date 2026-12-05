# OPT-1.3B on SST-2 with ten directions per client

Snapshot verified at 2026-12-05 08:11:14 UTC+08:00. **6/12 runs reached 2,000 rounds.**

Full-parameter FP32 prompt-based classification. Training data is partitioned among eight clients with Dirichlet α = 1. Each round selects two clients. Each selected client evaluates ten centered finite differences on one batch of 32 examples, plus one unperturbed forward for diagnostics. Each client contributes one update. All arms use a constant learning rate of 2e-6 and perturbation scale 1e-3.

Fisher allocates probes over three interleaved blocks using past utility from the binary predictive distributions. DeComFL shares full-dimensional direction seeds, FedMeZO draws independent full-dimensional directions, and FedKSeed draws from a fixed 4,096-seed pool. The DeComFL arm uses the common two-sided estimator. Accuracy and cross-entropy are measured on the 872-example SST-2 validation split.

## Matched results at round 1,275

Each run used 53,550 training batch forwards at this evaluation. Within each seed, the four methods used the same per-round client and batch selections. The ± values are sample standard deviations across seeds 0, 1, and 2. Evaluation forwards are excluded.

| Method | Validation accuracy | Validation cross-entropy |
|---|---:|---:|
| Fisher block allocation | 92.05% ± 0.18 pp | 0.21511 ± 0.00339 |
| FedMeZO | 91.86% ± 0.11 pp | 0.21730 ± 0.00349 |
| FedKSeed | 91.70% ± 0.35 pp | 0.21563 ± 0.00522 |
| DeComFL | 91.93% ± 0.24 pp | 0.21908 ± 0.00400 |

![Validation accuracy and cross-entropy through the last common evaluation](curves.png)

## Latest evaluations

Each cell shows the latest evaluated round, validation accuracy, and validation cross-entropy. The CSV also records the latest saved training round.

| Method | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Fisher block allocation | r2,000 · 92.43% · 0.19969 | r2,000 · 92.89% · 0.19510 | r2,000 · 92.89% · 0.19417 |
| FedMeZO | r2,000 · 93.23% · 0.19280 | r1,700 · 92.66% · 0.20820 | r1,425 · 92.20% · 0.21032 |
| FedKSeed | r2,000 · 93.12% · 0.19581 | r1,800 · 93.12% · 0.19968 | r1,275 · 92.09% · 0.20986 |
| DeComFL | r2,000 · 91.97% · 0.19833 | r1,750 · 92.55% · 0.19827 | r1,350 · 91.97% · 0.21525 |

Fisher finished all three seeds with 92.74% ± 0.26 pp accuracy and 0.19632 mean cross-entropy.

Async FedZO, federated PAZO-P, FedKSeed-Pro, and HiSo were not run under this protocol.

## Files

- [curves.csv](curves.csv) contains each observed validation evaluation.
- [matched_means.csv](matched_means.csv) contains the values used in the plot.
- [runs.csv](runs.csv) contains completion, latest and best evaluation metrics, and GPU peak allocation.
- [run_manifests.json](run_manifests.json) records the resolved configurations, hardware, software versions, and source hashes.
