# BFIC-THAP v2

`BFIC-THAP v2`, `THAP v2`, and the runtime arm `bfic_thap_full` refer to the
same complete algorithm. `THAP` is the short name for Trusted History and
Active Probing. The `bfic_` prefix identifies the BFIC implementation family,
and `v2` identifies this implementation revision.

THAP v2 keeps the BFIC action as one normalized combined direction

`q = c_t (U a + beta epsilon v_new)`

and makes every decision prequential. The two signed forwards use the same
batch and this same `q`, then the center weights are restored exactly before the
single update `theta <- theta - lr * s * q`.

## Evidence loops

- `history_trust` is updated only by history-only active audits. It scales the
  exploitation part of `a` and is independent of the new-direction predictor.
- `identification_need` is driven by posterior uncertainty, audit NIS, and
  cross-round drift. Every ten local steps schedules an audit. On the separate
  five-step grid it can schedule an additional audit when the pre-registered
  need threshold is high. Audit coefficients are selected from trusted-history,
  uncertain-coordinate, balanced-sign, and controlled-perturbation actions by
  an information-gain plus immediate-history utility.
- `innovation_skill` is updated only on uniformly random innovation probes.
  For a pre-measurement feature `phi(v_new)`, the residual target is

  `r_target = (y - a^T mean_h) / (beta epsilon)`.

  Its noise includes `R_effective + a^T P a`, divided by
  `(beta epsilon)^2`. The skill statistic compares the history-only squared
  error with the full residual prediction squared error. A greedy candidate is
  enabled only after the rolling incremental advantage is positive and stable.

The full candidate score uses the final normalized direction for every seed.
With `s_hat_j = c_j (history_prediction + beta epsilon r_hat_j)` and
posterior standard deviation `sd_j`, the descent proxy is

`gain_LCB_j = max(abs(s_hat_j) - kappa_unc * sd_j, 0)^2`.

The score adds the registered novelty term only after the innovation gate has
opened. Before that, the candidate is uniform random. Candidate scores use no
complete model forward.

## Feature and lifecycle rules

The activation hook uses the formal task scoring masks, excludes padding, and
keeps score/context groups. A fixed per-client scale is established from the
first valid cache, so historical and candidate rows remain in one unit system.
Missing pre-measurement cache forces random innovation and blocks RLS updates.
After the two forwards, the selected seed may receive a postmeasurement feature
for diagnostics and admission. That feature cannot affect the current choice.

A new direction requires a valid postmeasurement feature, valid prequential
residual evidence, novelty, and a 20-local-step admission cooldown. An admitted
code has an 80-local-step minimum lifetime. `last_used_step` changes only when
a code has a non-negligible coefficient. Eviction uses absolute feature
correlation and lifecycle statistics, and seed-mapped measurement rank ignores
codes that have already left the active dictionary.

The paired per-example losses provide

`R_sample = sum_b (d_b - mean(d))^2 / (B (B-1))`,

with `d_b = (loss_plus_b - loss_minus_b) / (2 mu c_t)`. The logged
`R_effective` includes the registered observation floor and this sample-noise
estimate.

## Formal run

- GitHub baseline `CyberStaZJU/FederatedZO` main commit
  `776a6d01931b413eab59febd3b9170a131b76e54`
- Upstream commit `7fbab7725ae54c71f64019598da5b9c5d77656d8`
- Source manifest `opt_glue_pair_label50c200_20261205`
- Five tasks, 20 clients, 5 selected, 10 local steps, batch 4, 500 rounds,
  `lr=1e-6`, `mu=1e-3`, two training forwards per local step
- Canonical arm `bfic_thap_full` only
- Seeds `0, 1, 2`

FedMeZO, FedKSeed, and DeComFL are historical comparison results. Their source
code remains available for identity checks and their old result archives are
read separately. They are not launched by this queue.

The formal result directory is created only after the code and environment
identity checks pass. Existing BFIC fix1 runs are kept under their original run
ID.

## Published SST-2 result

The [SST-2 seed-0 snapshot](../results/opt-glue/2026-12-12-bfic-thap-v2-sst2-seed0/README.md)
completed 500 rounds and 50,000 training forwards. Accuracy peaked at 90.48%
at round 225 and was 79.47% at round 500.
