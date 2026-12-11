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
                         EVAL_BATCH_SIZE, PRIOR_VAR_H, PRIOR_VAR_R)
from bfic_rng import SparseDirections, make_pool, stream, build_sample_indices
from bfic_features import (inspect_layout, build_probes, probe_flat_indices,
                           ActivationCache, feature_matrix, compose_scale,
                           innovation_scores, standardize, effective_rank,
                           scoring_feature_masks)
from bfic_state import ClientState


def classification_diagnostics(logits, labels):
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
    return dict(
        loss=float(F.cross_entropy(logits, labels).item()),
        accuracy=float((predictions == labels).float().mean().item()),
        margin=float(margins.mean().item()),
        abs_margin=float(margins.abs().mean().item()),
        predicted_counts=[int(v) for v in counts.detach().cpu().tolist()],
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

        # --- candidate pool and functional features (0 complete model forwards)
        pool = make_pool(base_seed, N_CANDIDATES)
        confidence, stale = state.cache_confidence(number)
        use_scoring = (not stale) and state.cache_valid
        code_seeds = [int(c["seed"]) for c in state.codes]
        all_seeds = pool + code_seeds
        t0 = time.perf_counter()
        if use_scoring:
            raw = feature_matrix(self.sparse, all_seeds, self.probes,
                                 self.probe_indices, state.cache_values,
                                 confidence)
            scale = compose_scale(raw[:len(pool)])
            features = raw / scale
            # Apply confidence after the shared scale. Applying it before
            # normalisation would cancel the confidence factor.
            features *= confidence
        else:
            raw = np.zeros((len(all_seeds), FEATURE_DIM), dtype=np.float64)
            scale = 1.0
            features = raw
        self.timing["sketch"] += time.perf_counter() - t0
        phi_candidates = features[:len(pool)]
        phi_codes = (features[len(pool):] if use_scoring
                     else state.history_features() / scale)

        # --- determine the audit/sign path before scoring the full direction
        audit, audit_reason = state.should_audit()
        sign_rng = stream(self.seed, number, slot, step_index, SIGN_TAG)
        eps_new = int(sign_rng.integers(0, 2)) * 2 - 1
        beta_eff = 0.0 if audit else BETA
        predictor_ready = state.rls_samples >= cfg.get("bfic", {}).get(
            "ridge_min_samples", 8)
        history_gate = float(state.predictor_gate if predictor_ready else 1.0)
        predictor_fallback = bool(
            not audit and predictor_ready and history_gate <= 0.0)
        if predictor_fallback:
            beta_eff = 1.0

        eps_rng = stream(self.seed, number, slot, step_index, EPSILON_TAG)
        epsilons = eps_rng.choice(np.asarray([-1.0, 1.0]), size=len(state.codes))
        w, b, a, posterior_sd = state.history_coefficients(RHO, GAMMA, epsilons)
        if not audit:
            a = history_gate * a
        if predictor_fallback:
            a = np.zeros_like(a)
        age_norm = float(np.mean([c["age"] for c in state.codes])) if state.codes else 0.0
        unc_norm = float(np.mean(posterior_sd) / np.sqrt(PRIOR_VAR_H)) if len(posterior_sd) else 0.0

        phi_history = (phi_codes.T @ a if len(a)
                       else np.zeros(FEATURE_DIM, dtype=np.float64))
        phi_mixed = np.broadcast_to(
            phi_history, (len(pool), FEATURE_DIM)).copy()
        if not audit:
            phi_mixed += beta_eff * eps_new * phi_candidates

        # The update is -lr * s(q) * q, so the first-order descent proxy is
        # invariant to q -> -q. Score the complete mixed direction used by
        # the two signed forwards, including the sampled new sign.
        t0 = time.perf_counter()
        U, gram_status = innovation_scores(phi_candidates, phi_codes)
        d_hat_mixed, sd_mixed = state.predict(phi_mixed, age_norm, unc_norm)
        d_hat_candidate, sd_candidate = state.predict(
            phi_candidates, age_norm, unc_norm)
        predicted_descent = d_hat_mixed ** 2 - KAPPA_UNC * sd_mixed ** 2
        score = standardize(predicted_descent) + LAMBDA_NOVELTY * standardize(U)
        score = np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
        self.timing["scoring"] += time.perf_counter() - t0

        greedy_rng = stream(self.seed, number, slot, step_index, GREEDY_TAG)
        greedy_enabled = bool(
            self.arm == "bfic_full" and use_scoring and not audit
            and predictor_ready and state.predictor_allows_greedy()
            and not predictor_fallback)
        use_greedy = (greedy_enabled
                      and float(greedy_rng.random()) < GREEDY_FRACTION)
        random_rng = stream(self.seed, number, slot, step_index, RANDOM_TAG)
        selected = int(np.argmax(score)) if use_greedy else int(random_rng.integers(0, len(pool)))
        mode = "audit" if audit else ("greedy" if use_greedy else "random")
        greedy_index = int(np.argmax(score))
        rank = int(1 + np.sum(score > score[selected]))

        # --- additive combined direction (coefficients recorded for replay)
        terms = [(int(c["seed"]), float(a[i])) for i, c in enumerate(state.codes)]
        if not audit:
            terms.append((int(pool[selected]), beta_eff * eps_new))
        if not terms:
            raise RuntimeError("empty combined direction")
        state.touch_history()

        t0 = time.perf_counter()
        c_t, raw_second_moment, block_scales = self.sparse.norm_scale(
            terms, self.sample_indices, self.sample_bounds)
        self.timing["combine"] += time.perf_counter() - t0
        self._check(c_t, "norm_scale")

        # --- the two signed forwards (the ONLY complete model forwards here)
        inputs, labels = self.task.batch("train", indices)
        self.step_anchor.copy_(self.weights)
        losses = []
        train_stats = []
        self.collector.begin_forwards(scoring_feature_masks(inputs))
        try:
            for sign in (1, -1):
                self.weights.copy_(self.step_anchor)
                self._apply(terms, sign * cfg["mu"] * c_t)
                logits = self.task.scores(inputs)
                train_stats.append(classification_diagnostics(logits, labels))
                losses.append(train_stats[-1]["loss"])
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

        # --- parameter update, then exact state update
        t0 = time.perf_counter()
        self._apply(terms, -cfg["lr"] * slope * c_t)
        self.timing["combine"] += time.perf_counter() - t0

        y = slope / c_t                       # normalised directional derivative
        # The codebook stores RAW features: a later step may compose the stored
        # directions with a different shared scale, and raw rows stay additive.
        phi_new = (raw[selected] if not audit else np.zeros(FEATURE_DIM))
        phi_q = phi_mixed[selected]
        predictor_x = state.predictor_features(phi_q, age_norm, unc_norm)

        kalman_row = np.concatenate([a, [beta_eff * eps_new]]) if not audit else a
        prior_mean = (float(d_hat_candidate[selected])
                      if (not audit and state.rls_samples >= 8) else 0.0)
        prior_var = (float(min(max(sd_candidate[selected] ** 2, 1.0), PRIOR_VAR_R))
                     if not audit else 0.0)
        kalman = state.kalman_observe(kalman_row, y, has_new=not audit,
                                      new_prior_mean=prior_mean,
                                      new_prior_var=prior_var,
                                      new_seed=(int(pool[selected]) if not audit else None))
        quality = state.observe_predictor_quality(
            y, float(d_hat_mixed[selected]),
            exploratory=(not audit and not use_greedy and use_scoring))
        prediction_error = state.rls_observe(
            predictor_x, y, float(d_hat_mixed[selected]))

        eviction = None
        code_admitted = False
        code_inserted = False
        admission_reason = "audit"
        if not audit:
            code_admitted, admission_reason = state.admit_code(phi_new, U[selected])
            if code_admitted:
                before_codes = len(state.codes)
                eviction, _ = state.insert(
                    pool[selected], phi_new, kalman["new_mean"], kalman["new_var"],
                    kalman["full_P"], number, step_index, reason=admission_reason,
                    global_step=state.total_steps)
                code_inserted = (len(state.codes) > before_codes
                                 if before_codes < K else eviction is not None)
                if not code_inserted:
                    admission_reason = "minimum_lifetime"
        state.total_steps += 1
        if audit:
            state.audits += 1
        state.set_cache(self.collector.values, number)

        # --- diagnostics
        coeff_norm = float(np.sqrt(sum(coef * coef for _, coef in terms)))
        param_change = abs(cfg["lr"] * slope * c_t) * coeff_norm * np.sqrt(self.weights.numel())
        rank_rows = state.measurement_rank()
        self._check(param_change, "param_change")
        row = dict(
            record_type="step",
            round=int(number), client=int(client_id), slot=int(slot),
            local_step=int(step_index), arm=self.arm, seed=self.seed,
            mode=mode, audit=bool(audit), audit_reason=audit_reason,
            base_seed=int(base_seed), n_candidates=len(pool),
            selected_index=selected, selected_seed=int(pool[selected]),
            score_rank=rank, greedy_index=greedy_index,
            greedy_enabled=greedy_enabled,
            predictor_ready=predictor_ready,
            predictor_gate=float(state.predictor_gate),
            history_gate=history_gate,
            predictor_fallback=predictor_fallback,
            predicted_gain=float(d_hat_mixed[selected]),
            predicted_sd=float(sd_mixed[selected]),
            predicted_candidate_derivative=float(d_hat_candidate[selected]),
            predicted_candidate_sd=float(sd_candidate[selected]),
            predicted_mixed_derivative=float(d_hat_mixed[selected]),
            predicted_mixed_sd=float(sd_mixed[selected]),
            predicted_descent=float(predicted_descent[selected]),
            innovation_U=float(U[selected]), score=float(score[selected]),
            score_max=float(score.max()), score_min=float(score.min()),
            score_mean=float(score.mean()), score_std=float(score.std()),
            greedy_minus_random_score=float(score[greedy_index] - score[selected]),
            actual_normalized_slope=float(y), raw_slope=float(slope),
            prediction_error=float(prediction_error),
            predictor_quality_advantage=(
                None if quality is None else quality["advantage"]),
            predictor_quality_status=(
                None if quality is None else quality["status"]),
            audit_error=float(kalman["innovation"]) if audit else None,
            rho=RHO, gamma=GAMMA, beta=beta_eff, epsilon_new=eps_new,
            exploitation_weight=float(np.linalg.norm(RHO * w)),
            identification_strength=float(np.linalg.norm(GAMMA * epsilons * b)),
            history_coefficients=[round(float(v), 8) for v in a],
            norm_c=float(c_t), raw_second_moment=float(raw_second_moment),
            block_variance_max=float(max(v for _, v in block_scales)),
            block_variance_min=float(min(v for _, v in block_scales)),
            slope=float(slope), param_change_norm=float(param_change),
            posterior_trace=float(kalman["posterior_trace"]),
            posterior_min_eig=float(kalman["min_eig"]),
            measurement_effective_rank=rank_rows,
            codebook_size=len(state.codes), cache_confidence=float(confidence),
            cache_stale=bool(stale), gram_status=gram_status,
            code_admitted=bool(code_admitted), code_inserted=bool(code_inserted),
            admission_reason=admission_reason,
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
                    np.asarray(eviction["posterior_before"], dtype=np.float64).tobytes()).hexdigest()[:16],
                posterior_after_digest=hashlib.sha256(
                    np.asarray(eviction["posterior_after"], dtype=np.float64).tobytes()).hexdigest()[:16],
            ))
        step = dict(
            seed=int(base_seed), slope=float(slope), batch_indices=list(indices),
            terms=[[int(s), float(c)] for s, c in terms], norm_c=float(c_t),
            epsilon_new=eps_new, mode=mode, selected_index=selected,
            selected_seed=int(pool[selected]), pool_tag=int(POOL_TAG),
            beta=float(beta_eff), gram_status=gram_status,
            forwards=2,
        )
        return step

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
