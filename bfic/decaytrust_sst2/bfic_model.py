"""BFIC trainer: one combined two-sided probe per local step.

Strict invariants (tested in bfic_tests.py):
  * exactly 2 full model forwards per local step (ordinary / audit / random);
  * 0 model forwards for scoring the 100 candidates;
  * both signs use the same batch and the same combined direction q_t;
  * the centre weights are restored exactly before the parameter update;
  * no backward(), no autograd graph, no extra unperturbed forward;
  * every parameter (including embeddings / LayerNorm / head) is perturbed
    by the full combined direction through CudaDirections.apply on task.flat.
"""
import hashlib
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from bfic_config import (K, FEATURE_DIM, N_CANDIDATES, RHO, GAMMA, BETA,
                         LAMBDA_NOVELTY, KAPPA_UNC, GREEDY_FRACTION, MU, LR,
                         POOL_TAG, SIGN_TAG, EPSILON_TAG, GREEDY_TAG, RANDOM_TAG,
                         EVAL_BATCH_SIZE, PRIOR_VAR_H, PRIOR_VAR_R, R_OBS,
                         R_SAMPLE_FLOOR, R_SAMPLE_CEILING, SIGNAL_MIN_SAMPLES)
from bfic_rng import SparseDirections, make_pool, stream, build_sample_indices
from bfic_features import (inspect_layout, build_probes, probe_flat_indices,
                           ActivationCache, feature_matrix, compose_scale,
                           innovation_scores, standardize, effective_rank,
                           scoring_feature_masks)
from bfic_state import ClientState


def classification_diagnostics(logits, labels, loss_vector=None):
    """Summarise a classification forward without adding another forward."""
    if logits.ndim != 2:
        raise ValueError(f"expected [batch, classes] logits, got {tuple(logits.shape)}")
    labels = labels.to(dtype=torch.long)
    predictions = logits.argmax(dim=-1)
    true_logits = logits.gather(1, labels.view(-1, 1)).squeeze(1)
    if logits.shape[1] > 1:
        alternatives = logits.clone()
        alternatives.scatter_(1, labels.view(-1, 1), -torch.inf)
        margins = true_logits - alternatives.max(dim=1).values
    else:
        margins = true_logits
    counts = torch.bincount(predictions, minlength=logits.shape[1])
    if loss_vector is None:
        loss_vector = F.cross_entropy(logits, labels, reduction="none")
    return dict(
        loss=float(loss_vector.mean().item()),
        accuracy=float((predictions == labels).float().mean().item()),
        margin=float(margins.mean().item()),
        abs_margin=float(margins.abs().mean().item()),
        predicted_counts=[int(v) for v in counts.detach().cpu().tolist()],
        loss_vector=loss_vector.detach().float().cpu().numpy(),
    )


class BFICModel:
    def __init__(self, task, parts, config, directions_type, out_dir, arm, seed):
        self.task, self.parts, self.config = task, parts, config
        self.arm, self.seed = arm, int(seed)
        self.weights = task.flat
        self.server = self.weights.clone()
        self.step_anchor = torch.empty_like(self.weights)
        self.sum_delta = torch.empty_like(self.weights)
        self.noise = directions_type(self.weights.numel(), self.weights.dtype,
                                     self.weights.device)
        self.sparse = SparseDirections(self.weights.numel(), self.weights.device)
        all_params, linear_blocks = inspect_layout(task.model, task.flat)
        self.all_params = all_params
        self.probes = build_probes(linear_blocks, n=FEATURE_DIM)
        self.probe_indices = probe_flat_indices(self.probes)
        self.sample_indices, self.sample_bounds = build_sample_indices(
            all_params, self.weights.numel())
        self.collector = ActivationCache(task.model, self.probes)
        self.states = {cid: ClientState(cid) for cid in range(config["clients"])}
        self.state_dir = out_dir / "state"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.num_forwards = 0
        self.eval_forwards = 0
        self.diagnostics = []
        self.timing = dict(scoring=0.0, sketch=0.0, combine=0.0, restore=0.0)
        self.anomalies = 0

    # ------------------------------------------------------------------ helpers
    def sampled_digest(self):
        sample = self.server[::10007]
        if not torch.isfinite(sample).all().item():
            raise FloatingPointError("nonfinite sampled server weights")
        return hashlib.sha256(sample.contiguous().cpu().numpy().tobytes()).hexdigest()

    def digest(self):
        """Compatibility alias for older checkpoint replay callers."""
        return self.sampled_digest()

    def _check(self, value, label):
        if not np.isfinite(value):
            self.anomalies += 1
            raise FloatingPointError(f"nonfinite {label}")

    def collect_client_delta(self):
        self.step_anchor.copy_(self.weights).sub_(self.server)
        self.sum_delta.add_(self.step_anchor)

    def aggregate(self):
        self.server.add_(self.sum_delta, alpha=1 / len(self.parts))

    def _apply(self, terms, factor):
        self.noise.apply(self.weights,
                         [(int(seed), float(factor * coef)) for seed, coef in terms])

    def take_diagnostics(self):
        rows = self.diagnostics
        self.diagnostics = []
        return rows

    def close(self):
        self.collector.close()

    # ------------------------------------------------------------------ one step
    def local_step(self, number, slot, client_id, step_index, indices, base_seed):
        cfg = self.config
        state = self.states[client_id]
        t_start = time.perf_counter()
        timing_before = dict(self.timing)

        # Candidate features are pre-measurement evidence. A missing cache
        # forces uniform innovation selection and cannot train any predictor.
        pool = make_pool(base_seed, N_CANDIDATES)
        confidence, stale = state.cache_confidence(number)
        use_scoring = bool(not stale and state.cache_valid)
        code_seeds = [int(c["seed"]) for c in state.codes]
        all_seeds = pool + code_seeds
        t0 = time.perf_counter()
        if use_scoring:
            raw = feature_matrix(
                self.sparse, all_seeds, self.probes, self.probe_indices,
                state.cache_values, confidence
            )
            if not state.feature_scale_set:
                state.set_feature_scale(compose_scale(raw[:len(pool)]))
            scale = state.feature_scale
            features = raw / scale
            phi_candidates = features[:len(pool)]
            phi_codes = features[len(pool):]
        else:
            raw = np.zeros((len(all_seeds), FEATURE_DIM), dtype=np.float64)
            scale = state.feature_scale
            features = raw
            phi_candidates = np.zeros((len(pool), FEATURE_DIM), dtype=np.float64)
            phi_codes = np.zeros((len(code_seeds), FEATURE_DIM), dtype=np.float64)
        self.timing["sketch"] += time.perf_counter() - t0

        # The action type is decided before observing this step.
        audit, audit_reason = state.should_audit()
        sign_rng = stream(self.seed, number, slot, step_index, SIGN_TAG)
        eps_new = int(sign_rng.integers(0, 2)) * 2 - 1
        eps_rng = stream(self.seed, number, slot, step_index, EPSILON_TAG)
        epsilons = eps_rng.choice(np.asarray([-1.0, 1.0]), size=len(state.codes))

        w, b, base_a, posterior_sd = state.history_coefficients(
            RHO, GAMMA, epsilons
        )
        if audit:
            a, audit_info_gain, audit_criterion = state.audit_coefficients(
                base_coefficients=w
            )
            beta_eff = 0.0
            eps_new = 0
        else:
            a = base_a
            beta_eff = BETA
            audit_info_gain = 0.0
            audit_criterion = "none"

        history_pred = state.history_prediction(a)
        age_norm = float(np.mean([c["age"] for c in state.codes])) if state.codes else 0.0
        unc_norm = float(np.mean(posterior_sd) / np.sqrt(PRIOR_VAR_H)) if len(posterior_sd) else 0.0

        # Score the final normalized combination. No model forward is used.
        # In the absence of held-out random evidence, the selection is forced
        # to random. The full-q score is only a conservative first-order proxy.
        t0 = time.perf_counter()
        if len(state.codes):
            phi_history = phi_codes.T @ a if use_scoring else np.zeros(FEATURE_DIM)
        else:
            phi_history = np.zeros(FEATURE_DIM)
        phi_mixed = np.broadcast_to(
            phi_history, (len(pool), FEATURE_DIM)
        ).copy()
        if not audit:
            phi_mixed += beta_eff * eps_new * phi_candidates

        residual_pred, residual_sd = state.predict_residual(
            phi_candidates, age_norm, unc_norm
        )
        candidate_scales = np.empty(len(pool), dtype=np.float64)
        pred_s = np.zeros(len(pool), dtype=np.float64)
        pred_sd_s = np.zeros(len(pool), dtype=np.float64)
        for candidate_index, candidate_seed in enumerate(pool):
            candidate_terms = [
                (int(c["seed"]), float(a[i]))
                for i, c in enumerate(state.codes)
                if abs(float(a[i])) > 1e-12
            ]
            if not audit:
                candidate_terms.append(
                    (int(candidate_seed), float(beta_eff * eps_new))
                )
            if candidate_terms:
                candidate_scales[candidate_index] = self.sparse.norm_scale(
                    candidate_terms, self.sample_indices, self.sample_bounds
                )[0]
            else:
                candidate_scales[candidate_index] = 1.0
            if audit:
                pred_y = history_pred
                pred_var = float(a @ state.P @ a) if len(a) else 0.0
            else:
                pred_y = history_pred + beta_eff * eps_new * residual_pred[candidate_index]
                pred_var = (
                    (float(a @ state.P @ a) if len(a) else 0.0)
                    + beta_eff * beta_eff * float(residual_sd[candidate_index] ** 2)
                )
            pred_s[candidate_index] = candidate_scales[candidate_index] * pred_y
            pred_sd_s[candidate_index] = candidate_scales[candidate_index] * np.sqrt(
                max(pred_var + R_OBS, 1e-12)
            )
        U, gram_status = innovation_scores(phi_candidates, phi_codes)
        gain_lcb = np.square(
            np.maximum(np.abs(pred_s) - KAPPA_UNC * pred_sd_s, 0.0)
        )
        score = gain_lcb + LAMBDA_NOVELTY * standardize(U)
        score = np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
        self.timing["scoring"] += time.perf_counter() - t0

        greedy_rng = stream(self.seed, number, slot, step_index, GREEDY_TAG)
        capable_of_greedy = bool(
            self.arm == "bfic_decaytrust"
            and not audit
            and use_scoring
            and state.predictor_allows_greedy()
            and state.rls_samples >= SIGNAL_MIN_SAMPLES
            and state.signal_confidence > 0.0
        )
        greedy_probability, greedy_cap, greedy_reason = (
            state.decaytrust_greedy_probability(
                number, confidence, capable_of_greedy
            )
        )
        use_greedy = bool(greedy_rng.random() < greedy_probability)
        if not audit:
            state.record_greedy_decision(use_greedy)
        random_rng = stream(self.seed, number, slot, step_index, RANDOM_TAG)
        selected = (
            int(np.argmax(score)) if use_greedy
            else int(random_rng.integers(0, len(pool)))
        )
        mode = "active_audit" if audit else (
            "innovation_greedy" if use_greedy else "innovation_random"
        )
        greedy_index = int(np.argmax(score))
        rank = int(1 + np.sum(score > score[selected]))

        terms = [
            (int(c["seed"]), float(a[i]))
            for i, c in enumerate(state.codes)
            if abs(float(a[i])) > 1e-12
        ]
        if not audit:
            terms.append((int(pool[selected]), float(beta_eff * eps_new)))
        if not terms:
            raise RuntimeError("empty combined direction")
        state.touch_history(a, audited=audit)

        t0 = time.perf_counter()
        c_t, raw_second_moment, block_scales = self.sparse.norm_scale(
            terms, self.sample_indices, self.sample_bounds
        )
        self.timing["combine"] += time.perf_counter() - t0
        self._check(c_t, "norm_scale")

        # These are the only two complete model forwards of this local step.
        inputs, labels = self.task.batch("train", indices)
        self.step_anchor.copy_(self.weights)
        losses = []
        loss_vectors = []
        train_stats = []
        self.collector.begin_forwards(scoring_feature_masks(inputs))
        try:
            for sign in (1, -1):
                self.weights.copy_(self.step_anchor)
                self._apply(terms, sign * cfg["mu"] * c_t)
                logits = self.task.scores(inputs)
                loss_vector = F.cross_entropy(logits, labels, reduction="none")
                stats = classification_diagnostics(logits, labels, loss_vector)
                train_stats.append(stats)
                losses.append(stats["loss"])
                loss_vectors.append(loss_vector.detach().float().cpu().numpy())
                self.num_forwards += 1
        finally:
            self.collector.end_forwards(number)
            t0 = time.perf_counter()
            self.weights.copy_(self.step_anchor)
            self.timing["restore"] += time.perf_counter() - t0
        if len(losses) != 2 or not all(math.isfinite(v) for v in losses):
            raise FloatingPointError("nonfinite perturbed loss")

        slope = (losses[0] - losses[1]) / (2 * cfg["mu"])
        self._check(slope, "slope")
        sample_derivative = (
            loss_vectors[0] - loss_vectors[1]
        ) / (2 * cfg["mu"] * c_t)
        if sample_derivative.size > 1:
            sample_mean = float(sample_derivative.mean())
            r_sample = float(
                np.sum((sample_derivative - sample_mean) ** 2)
                / (sample_derivative.size * (sample_derivative.size - 1))
            )
        else:
            r_sample = 0.0
        r_sample = float(np.clip(
            np.nan_to_num(r_sample, nan=R_SAMPLE_CEILING,
                          posinf=R_SAMPLE_CEILING, neginf=R_SAMPLE_FLOOR),
            R_SAMPLE_FLOOR, R_SAMPLE_CEILING
        ))
        r_effective = max(R_OBS + r_sample, R_SAMPLE_FLOOR)

        # Update the model once. The state update below uses pre-observation
        # predictions saved above.
        t0 = time.perf_counter()
        self._apply(terms, -cfg["lr"] * slope * c_t)
        self.timing["combine"] += time.perf_counter() - t0
        y = slope / c_t

        history_error = y - history_pred
        full_pred = history_pred
        if not audit:
            full_pred += beta_eff * eps_new * residual_pred[selected]
        full_error = y - full_pred
        a_var = float(a @ state.P @ a) if len(a) else 0.0

        if audit:
            kalman = state.kalman_observe(
                a, y, has_new=False, obs_noise=r_effective
            )
            nis = state.observe_history_audit(
                kalman["innovation"], kalman["S"]
            )
            quality = None
            residual_error = None
            signal_quality = None
        else:
            residual_valid = bool(
                use_scoring
                and np.all(np.isfinite(phi_candidates[selected]))
                and np.linalg.norm(phi_candidates[selected]) > 0
                and abs(beta_eff * eps_new) > 1e-8
            )
            residual_target = (
                (y - history_pred) / (beta_eff * eps_new)
                if residual_valid else 0.0
            )
            residual_noise = max(
                r_effective + a_var,
                R_SAMPLE_FLOOR
            ) / max((beta_eff * eps_new) ** 2, 1e-8)
            residual_x = state.predictor_features(
                phi_candidates[selected], age_norm, unc_norm
            )
            residual_error = state.rls_observe(
                residual_x, residual_target, residual_pred[selected],
                noise_var=residual_noise
            ) if residual_valid else None
            quality = state.observe_innovation_quality(
                history_error, full_error, not use_greedy, residual_valid
            )
            signal_quality = state.observe_signal_confidence(
                beta_eff * eps_new * residual_target,
                max(r_effective + a_var, R_SAMPLE_FLOOR),
                not use_greedy, residual_valid
            )
            kalman = state.kalman_observe(
                np.concatenate([a, [beta_eff * eps_new]]), y,
                has_new=True,
                new_prior_mean=float(residual_pred[selected]),
                new_prior_var=float(max(
                    residual_sd[selected] ** 2, R_OBS
                )),
                new_seed=int(pool[selected]),
                obs_noise=r_effective,
            )
            nis = None

        # Post-measurement features may be used for admission and diagnostics.
        # They cannot flow backward into the current selection or predictor gate.
        post_feature_valid = False
        post_feature = np.zeros(FEATURE_DIM, dtype=np.float64)
        if not audit and self.collector.valid:
            post_raw = feature_matrix(
                self.sparse, [pool[selected]], self.probes, self.probe_indices,
                self.collector.values, 1.0
            )[0]
            if not state.feature_scale_set:
                state.set_feature_scale(compose_scale(post_raw.reshape(1, -1)))
            post_feature = post_raw / state.feature_scale
            post_feature_valid = bool(
                np.all(np.isfinite(post_feature))
                and np.linalg.norm(post_feature) > 0
            )

        code_admitted = False
        code_inserted = False
        admission_reason = "audit"
        eviction = None
        if not audit:
            code_admitted, admission_reason = state.admit_code(
                post_feature, U[selected], feature_valid=post_feature_valid,
                residual_valid=residual_valid
            )
            if code_admitted:
                before_codes = len(state.codes)
                eviction, _ = state.insert(
                    pool[selected], post_feature, kalman["new_mean"],
                    kalman["new_var"], kalman["full_P"], number, step_index,
                    reason=admission_reason, global_step=state.total_steps
                )
                code_inserted = len(state.codes) > before_codes or eviction is not None
                if not code_inserted:
                    admission_reason = "minimum_lifetime"

        state.total_steps += 1
        if audit:
            state.audits += 1
        state.set_cache(self.collector.values, number)
        state.refresh_identification_need()

        coeff_norm = float(np.sqrt(sum(coef * coef for _, coef in terms)))
        param_change = abs(cfg["lr"] * slope * c_t) * coeff_norm * np.sqrt(self.weights.numel())
        rank_rows = state.measurement_rank()
        self._check(param_change, "param_change")
        row = dict(
            record_type="step",
            round=int(number), client=int(client_id), slot=int(slot),
            local_step=int(step_index), arm=self.arm, seed=self.seed,
            mode=mode, audit=bool(audit), audit_reason=audit_reason,
            audit_criterion=audit_criterion, audit_info_gain=float(audit_info_gain),
            base_seed=int(base_seed), n_candidates=len(pool),
            selected_index=selected, selected_seed=int(pool[selected]),
            score_rank=rank, greedy_index=greedy_index,
            greedy_enabled=capable_of_greedy, greedy_probability=float(greedy_probability),
            greedy_probability_cap=float(greedy_cap),
            greedy_reason=greedy_reason,
            signal_confidence=float(state.signal_confidence),
            signal_quality=(None if signal_quality is None else signal_quality),
            recent_greedy_fraction=float(state.recent_greedy_fraction()),
            history_trust=float(state.history_trust),
            innovation_skill=float(state.innovation_skill),
            identification_need=float(state.identification_need),
            prior_history_mean=float(history_pred),
            prior_history_sd=float(np.sqrt(max(a_var, 0.0))),
            prior_residual_mean=float(residual_pred[selected]) if not audit else 0.0,
            prior_residual_sd=float(residual_sd[selected]) if not audit else 0.0,
            pred_y_history=float(history_pred),
            pred_y_full=float(full_pred),
            actual_y=float(y),
            prequential_residual=float(full_error),
            incremental_adv=(
                None if quality is None else quality["advantage"]
            ),
            innovation_skill_status=(
                None if quality is None else quality["status"]
            ),
            is_unbiased_exploration_sample=bool(
                not audit and not use_greedy and use_scoring
            ),
            residual_prediction_error=(
                None if residual_error is None else float(residual_error)
            ),
            R_sample=float(r_sample), R_effective=float(r_effective),
            history_audit_nis=(None if nis is None else float(nis)),
            predicted_full_s=float(pred_s[selected]),
            predicted_full_sd_s=float(pred_sd_s[selected]),
            predicted_gain_lcb=float(gain_lcb[selected]),
            innovation_U=float(U[selected]),
            score=float(score[selected]),
            score_max=float(score.max()), score_min=float(score.min()),
            score_mean=float(score.mean()), score_std=float(score.std()),
            candidate_selected_rank=rank,
            candidate_score_gap=float(score[greedy_index] - score[selected]),
            actual_normalized_slope=float(y), raw_slope=float(slope),
            rho=RHO, gamma=GAMMA, beta=beta_eff, epsilon_new=eps_new,
            history_coefficients=[round(float(v), 8) for v in a],
            norm_c=float(c_t), raw_second_moment=float(raw_second_moment),
            q_sample_norm=float(c_t * np.sqrt(raw_second_moment)),
            q_prev_cosine=None,
            actual_update_norm_sample=float(abs(cfg["lr"] * slope) *
                                           c_t * np.sqrt(raw_second_moment)),
            cumulative_weight_distance_sample=None,
            block_variance_max=float(max(v for _, v in block_scales)),
            block_variance_min=float(min(v for _, v in block_scales)),
            slope=float(slope), param_change_norm=float(param_change),
            posterior_trace=float(kalman["posterior_trace"]),
            posterior_min_eig=float(kalman["min_eig"]),
            measurement_effective_rank=rank_rows,
            codebook_size=len(state.codes), cache_confidence=float(confidence),
            cache_valid_before_measurement=bool(use_scoring),
            feature_phase="premeasurement" if use_scoring else "missing_before_measurement",
            postmeasurement_feature_valid=bool(post_feature_valid),
            feature_scale=float(state.feature_scale),
            cache_stale=bool(stale), gram_status=gram_status,
            code_admitted=bool(code_admitted), code_inserted=bool(code_inserted),
            admission_reason=admission_reason,
            code_lifetime=(
                None if not code_inserted else
                int(state.codes[-1].get("born_step", state.total_steps))
            ),
            code_used=sum(1 for c in state.codes if c.get("last_used_step") == state.total_steps),
            dictionary_turnover=int(state.evictions),
            train_loss_plus=float(train_stats[0]["loss"]),
            train_loss_minus=float(train_stats[1]["loss"]),
            train_loss_mean=float(np.mean([v["loss"] for v in train_stats])),
            train_accuracy_plus=float(train_stats[0]["accuracy"]),
            train_accuracy_minus=float(train_stats[1]["accuracy"]),
            train_margin_plus=float(train_stats[0]["margin"]),
            train_margin_minus=float(train_stats[1]["margin"]),
            train_margin_mean=float(np.mean([v["margin"] for v in train_stats])),
            train_abs_margin_mean=float(np.mean([v["abs_margin"] for v in train_stats])),
            train_pred_counts_plus=train_stats[0]["predicted_counts"],
            train_pred_counts_minus=train_stats[1]["predicted_counts"],
            forwards=2, eval_forwards=0,
            evicted_seed=(eviction or {}).get("evicted_seed"),
            inserted_seed=(eviction or {}).get("inserted_seed"),
            eviction_reason=(eviction or {}).get("eviction_reason"),
            scoring_seconds=float(self.timing["scoring"] - timing_before["scoring"]),
            sketch_seconds=float(self.timing["sketch"] - timing_before["sketch"]),
            combine_seconds=float(self.timing["combine"] - timing_before["combine"]),
            restore_seconds=float(self.timing["restore"] - timing_before["restore"]),
            step_seconds=float(time.perf_counter() - t_start),
            numerical_anomalies=self.anomalies,
        )
        self.diagnostics.append(row)
        if eviction:
            self.diagnostics.append(dict(
                record_type="eviction",
                round=int(number), client=int(client_id), slot=int(slot),
                local_step=int(step_index), arm=self.arm, seed=self.seed,
                evicted_seed=eviction["evicted_seed"],
                inserted_seed=eviction["inserted_seed"],
                eviction_reason=eviction["eviction_reason"],
                posterior_before_digest=hashlib.sha256(
                    np.asarray(eviction["posterior_before"], dtype=np.float64).tobytes()
                ).hexdigest()[:16],
                posterior_after_digest=hashlib.sha256(
                    np.asarray(eviction["posterior_after"], dtype=np.float64).tobytes()
                ).hexdigest()[:16],
            ))
        return dict(
            seed=int(base_seed), slope=float(slope), batch_indices=list(indices),
            terms=[[int(s), float(c)] for s, c in terms], norm_c=float(c_t),
            epsilon_new=eps_new, mode=mode, selected_index=selected,
            selected_seed=int(pool[selected]), pool_tag=int(POOL_TAG),
            beta=float(beta_eff), gram_status=gram_status,
            forwards=2,
        )
    # ------------------------------------------------------------------ round
    def train_round(self, number, ids):
        cfg = self.config
        self.num_forwards = 0
        self.sum_delta.zero_()          # empty_like storage is uninitialised
        clients = []
        start = time.monotonic()
        for slot, client_id in enumerate(ids):
            state = self.states[client_id]
            state.drift(number)
            self.weights.copy_(self.server)
            batch_rng = np.random.default_rng([cfg["seed"], number, slot, 529])
            direction_rng = np.random.default_rng([cfg["seed"], number, slot, 161])
            base_seeds = direction_rng.integers(0, 10**9,
                                                size=cfg["local_steps"]).tolist()
            steps = []
            for step_index, base_seed in enumerate(base_seeds):
                indices = batch_rng.choice(self.parts[slot], cfg["batch_size"],
                                           replace=False).tolist()
                steps.append(self.local_step(number, slot, client_id, step_index,
                                             indices, int(base_seed)))
            clients.append(dict(client=slot, client_id=int(client_id), steps=steps))
            self.collect_client_delta()
        self.aggregate()
        if self.num_forwards != len(ids) * cfg["local_steps"] * 2:
            raise RuntimeError(f"forward budget violated: {self.num_forwards}")
        return dict(round=int(number), clients=clients,
                    train_forwards=self.num_forwards,
                    seconds=time.monotonic() - start,
                    anchor_sampled_digest=self.sampled_digest())

    # ------------------------------------------------------------------ eval
    def evaluate(self):
        self.collector.enabled = False
        self.weights.copy_(self.server)
        result = self.task.evaluate(self.config["eval_batch_size"])
        self.eval_forwards += math.ceil(len(self.task.data["validation"]["label"])
                                        / self.config["eval_batch_size"])
        if not math.isfinite(result["loss"]):
            raise FloatingPointError("nonfinite validation loss")
        return result

    # ------------------------------------------------------------------ replay
    def replay(self, record, number):
        self.load_states(number)
        self.sum_delta.zero_()
        for client in record["clients"]:
            self.weights.copy_(self.server)
            for step in client["steps"]:
                terms = [(int(s), float(c)) for s, c in step["terms"]]
                self.noise.apply(self.weights, [
                    (s, -self.config["lr"] * step["slope"] * step["norm_c"] * c)
                    for s, c in terms])
            self.collect_client_delta()
        self.aggregate()
        expected = record.get("anchor_sampled_digest", record.get("anchor_digest"))
        if expected is None:
            raise RuntimeError("checkpoint record has no sampled anchor digest")
        if self.sampled_digest() != expected:
            raise RuntimeError(f"checkpoint replay mismatch at round {record['round']}")

    # ------------------------------------------------------------------ states
    def save_states(self, number):
        payload = {}
        for cid, state in self.states.items():
            for key, value in state.state_dict().items():
                payload[f"c{cid}_{key}"] = np.asarray(value)
        path = self.state_dir / f"r{number:04d}.npz"
        np.savez_compressed(path, **payload)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def load_states(self, number):
        path = self.state_dir / f"r{number:04d}.npz"
        if not path.exists():
            raise FileNotFoundError(f"missing client state checkpoint {path}")
        with np.load(path, allow_pickle=False) as data:
            for cid in range(self.config["clients"]):
                prefix = f"c{cid}_"
                fields = {name[len(prefix):]: data[name]
                          for name in data.files if name.startswith(prefix)}
                self.states[cid] = ClientState.from_state_dict(fields)
        self.collector.values = np.zeros((len(self.probes),
                                          len(self.probes[0]["in_cols"])), dtype=np.float64)
        self.collector.valid = False
