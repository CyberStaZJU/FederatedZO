# BFIC repair notes

BFIC is the project's main algorithm for federated full-parameter zeroth-order fine-tuning. Each client maintains a small codebook of directions and selects a direction without adding model forwards. The formal run uses five local steps per client and exactly two forwards per step.

## Functional feature

For a linear block `l`, a probe direction is compressed into

\[
\phi_l(z) = \frac{1}{\sqrt{|I|}} \sum_{i \in I} z_{l,oi} x_{l,i}.
\]

The probe values are generated at global flat-parameter indices with the same counter-addressed RNG as the full direction. The feature map is linear in the direction. Mixed-direction features therefore satisfy

\[
\phi\left(\sum_i a_i Z_i\right) = \sum_i a_i \phi(Z_i).
\]

The `fix1` package uses one scalar scale shared by all candidates and history rows. Per-candidate L2 normalization would break this identity.

## Selection objective

The actual two-sided ZO update has the form

\[
\Delta\theta = -\eta s(q)q.
\]

A first-order loss improvement therefore follows the squared slope, up to the sign-invariant term

\[
s(q)^2.
\]

Candidate selection scores the final mixed direction, including the newly sampled epsilon term, rather than the signed derivative of an isolated candidate. The score uses

\[
z(\hat{s}^2 - \kappa \hat{\sigma}^2) + \lambda z(U).
\]

## Predictor consistency

The RLS predictor receives the mixed-direction feature and predicts the mixed-direction measurement before the observation enters the state. The logged residual is

\[
e_t = y_t - \hat{y}_t(q_t).
\]

The centered-gradient derivative remains the RLS target. A separate error scale records the residual magnitude used by diagnostics.

## Audits

The original trace threshold was too large relative to the observed covariance, so conditioned audits vanished after bootstrap. The fixed-period audit is now independent of anomaly triggers. Normal training keeps audits every ten local steps.

Measurement ranks are mapped through direction seeds. Dictionary reorder or eviction cannot silently change the meaning of a column.

## State consistency

Process noise increases the covariance between rounds. The same increment is applied to each stored code variance, keeping `P_ii` and `code["var"]` aligned.

Eviction uses absolute direction correlation because `Z` and `-Z` describe the same axis in a two-sided probe.

## Predictor fallback

The model tracks rolling out-of-sample predictor quality. Poor quality reduces history reuse and greedy selection over a hysteresis window. If the gate becomes too low, the step uses one random two-sided direction. This preserves the two-forward budget.

## Sentence-pair scoring

The historical formal source uses `causal_label` for MNLI, RTE and QNLI. Prompts end with a newline and candidate label tokens are encoded without a leading space. Feature hooks use the final non-padding token and preserve score/context position groups.

SST-2 and SST-5 retain the legacy suffix scorer.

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

## Current evidence

The complete SST-2 seed-0 run reached 720/872 (82.57%) after 500 rounds with 50,000 training forwards and no numerical anomaly. Its last validation loss was 0.403555.

The RTE seed-0 run was stopped by request after 209 rounds. Its latest evaluation was round 200 with 156/277 (56.32%) and loss 0.688198. This is a partial snapshot and does not support a final method comparison.

The [result page](../results/opt-glue/2026-12-11-bfic-fix1-seed0/README.md) includes curves, per-round records, diagnostic windows, code identity and stop status.

## Reproduction

Copy the published source manifest to

    <state_root>/manifests/opt_glue_pair_label50c200_20261205/

Copy `bfic/` to

    <state_root>/manifests/bfic_glue_500b4_fix1_20261211/

Run the integration tests and one real preflight before the formal queue. Both commands call the exact source scorer and CUDA direction implementation.

## Validation

The CUDA/Triton suite passes 59/59 checks. The repair covers mixed-direction scoring, additive features, paired predictor residuals, fixed-period audit, state variance synchronization, absolute-correlation eviction and predictor fallback.
