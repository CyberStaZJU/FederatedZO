# BFIC-THAP v2

BFIC-THAP v2 is the project's main federated full-parameter zeroth-order algorithm. It preserves the BFIC three-part action structure, exploitation of trusted history, active identification of that history, and controlled innovation, while separating the evidence used by each decision.

## Training action

Each client maintains active codebook directions `U=[u_1,...,u_K]`. A local action is

\[
q_{\mathrm{raw}} = Ua + \beta\epsilon v_{\mathrm{new}},
\qquad q = c_t q_{\mathrm{raw}},
\]

where one shared scalar `c_t` normalizes the complete sampled direction. The same batch and `q` are used for the two signed forwards,

\[
y = \frac{L(\theta+\mu q)-L(\theta-\mu q)}{2\mu c_t},
\]

the center weights are restored, and the single update is

\[
\theta \leftarrow \theta-\eta yq.
\]

The ordinary, audit, exploration and greedy paths all use exactly two complete model forwards. Candidate scoring uses zero additional forwards.

## Three independent evidence gates

`history_trust` estimates whether the current historical coefficients remain reliable. It changes only in history-only audits and controls the historical part `a`.

`identification_need` increases when posterior uncertainty, normalized audit residuals, model drift or seed-mapped design-rank gaps indicate that the current dictionary needs another measurement. A fixed local-step grid keeps audits active, while a separate pre-registered trigger can schedule additional audits.

`innovation_skill` estimates whether the 64-dimensional functional sketch predicts the incremental slope of an unseen direction. It changes only on uniformly random innovation probes, comparing

\[
(y-\hat y_H)^2-(y-\hat y_{H+I})^2.
\]

Greedy candidate search remains disabled until this incremental advantage is positive and stable across held-out random probes. History exploitation and new-direction prediction therefore have separate failure modes and fallback rules.

## Audit observations

An audit measures the history subspace with `beta=0`. Audit coefficients are selected from trusted-history, uncertain-coordinate, balanced-sign and controlled-perturbation actions. The selection combines information gain, an immediate history utility estimate and a posterior instability cost. The observation enters a seed-mapped Bayesian update.

The audit log records the selected coefficients, information gain, posterior trace before and after the update, normalized innovation squared and the audit criterion. Rank calculations use only seeds in the current active dictionary.

## Innovation residual predictor

For a random innovation probe, the residual label is

\[
r_{\mathrm{target}} =
\frac{y-a^\top\hat h}{\beta\epsilon}.
\]

This is an estimated residual target from the mixed observation, not an independently measured new-direction derivative. Its weight includes the paired sample variance, `a^T P a`, the observation floor and numerical uncertainty. Missing pre-measurement features skip the predictor update.

The full prediction is recorded before any state update. History-only and full mixed predictions are both retained for prequential diagnostics.

## Dictionary lifecycle

The active capacity is `K=8`. A new direction requires a valid postmeasurement feature, residual evidence, novelty, bounded absolute correlation with active directions and a 20-local-step admission cooldown. Admitted codes have an 80-local-step minimum lifetime.

`last_used_step` changes only for codes with a non-negligible coefficient. Eviction uses absolute correlation, real utilization, audit count, posterior uncertainty and age. Any insertion, eviction or reorder also permutes or removes rows and columns of the posterior, and `diag(P)` remains synchronized with stored code variance.

## Feature timing and scale

The task hook excludes padding and preserves formal score/context position groups. Selection uses only the premeasurement activation cache. After the two forwards, the selected seed may receive a postmeasurement feature for diagnostics and admission.

Each client establishes one fixed feature scale from its first valid cache. Historical and candidate rows share that scale, so the linear identity

\[
\phi\left(\sum_i a_iZ_i\right)=\sum_i a_i\phi(Z_i)
\]

is preserved.

## Observation noise

Per-example losses from the same two forwards give

\[
R_{\mathrm{sample}}=
\frac{\sum_b(d_b-\bar d)^2}{B(B-1)},
\qquad
d_b=\frac{\ell_{+,b}-\ell_{-,b}}{2\mu c_t}.
\]

`R_effective` combines this finite-sample estimate with the registered floor and the uncertainty from unadmitted new directions. The raw components are logged separately.

## Protocol

| Item | Value |
| --- | --- |
| Model | OPT-1.3B, FP32 full parameters |
| Clients | 20 total, 5 sampled each round |
| Local steps | 10 |
| Batch size | 4 |
| Rounds | 500 |
| Learning rate | `1e-6` |
| ZO radius | `1e-3` |
| Forwards | 2 per local step, 100 per round, 50,000 per group |
| Seeds | 0, 1, 2 |
| Tasks | SST-2, SST-5, MNLI matched, RTE, QNLI |

MNLI, RTE and QNLI use the historical `causal_label` scorer. SST-2 and SST-5 retain the legacy suffix scorer.

## Current evidence

The [SST-2 seed-0 snapshot](../results/opt-glue/2026-12-12-bfic-thap-v2-sst2-seed0/README.md) completed all 500 rounds and 50,000 training forwards. Validation peaked at 90.48% at round 225 and ended at 79.47% at round 500. This single-seed curve supports diagnosis of the late-training retracement. It does not establish a cross-seed method ranking.

The historical [BFIC-fix1 snapshot](../results/opt-glue/2026-12-11-bfic-fix1-seed0/README.md) remains available for comparison.
