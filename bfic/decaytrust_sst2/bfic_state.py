"""THAP v2 state with the BFIC-DecayTrust greedy controller.

history_trust is evidence about the already admitted codebook and is updated by
history-only audits. innovation_skill is evidence that the functional sketch
predicts the incremental residual of a new direction. It is updated only by
uniformly random innovation probes. identification_need controls how
aggressively the fixed audit codebook is used.

An innovation observation is an augmented linear measurement of the old history
and one temporary r_new coefficient. If the candidate is not admitted, that
temporary state is marginalised by retaining only the old block of the
posterior.
"""

from collections import deque

import numpy as np

from bfic_config import (
    K, FEATURE_DIM, PRIOR_VAR_H, PRIOR_VAR_R, R_OBS,
    Q_PROCESS_PER_ROUND, MEAN_DECAY_TAU, W_CLIP, AGE_TAU, KALMAN_JITTER,
    RIDGE_LAMBDA, RIDGE_FORGET, RIDGE_MIN_SAMPLES, RIDGE_SIGMA2,
    AUDIT_MIN_CODES, AUDIT_BOOTSTRAP_STEPS, AUDIT_BOOTSTRAP_EVERY,
    AUDIT_FIXED_PERIOD, AUDIT_TRACE_RATIO, AUDIT_RANK_GAP,
    AUDIT_ERROR_RATIO, EVICT_REDUNDANCY, EVICT_AGE, EVICT_UNCERTAINTY,
    EVICT_RECENCY, CACHE_STALE_ROUNDS, CACHE_STALE_CONFIDENCE,
    CACHE_FRESH_CONFIDENCE, IN_COORDS, CODE_MIN_LIFETIME,
    CODE_ADMISSION_COOLDOWN, CODE_ADMISSION_MIN_INNOVATION,
    CODE_ADMISSION_MAX_ABS_CORRELATION, PREDICTOR_WINDOW,
    PREDICTOR_MIN_EXPLORATION, PREDICTOR_BAD_STREAK, PREDICTOR_GOOD_STREAK,
    PREDICTOR_GATE_STEP, PREDICTOR_GREEDY_MIN_GATE, INNOVATION_ADV_MARGIN,
    SIGNAL_WINDOW, SIGNAL_MIN_SAMPLES, SIGNAL_SNR_FLOOR, SIGNAL_SNR_SCALE,
    HISTORY_TRUST_BAD_NIS, HISTORY_TRUST_GOOD_NIS, HISTORY_TRUST_DECAY,
    HISTORY_TRUST_RECOVERY, IDENTIFICATION_NEED_UNCERTAINTY,
    IDENTIFICATION_NEED_BAD_AUDIT, FEATURE_SCALE_FLOOR,
)
from bfic_features import effective_rank


PRED_DIM = FEATURE_DIM + 2


def _finite(value, default=0.0):
    value = float(value)
    return value if np.isfinite(value) else float(default)


def greedy_probability_cap(round_id):
    """Monotone round-based envelope for BFIC-DecayTrust."""
    from bfic_config import (GREEDY_CAP_MAX, GREEDY_CAP_MIN,
                             GREEDY_CAP_WARM_ROUNDS, GREEDY_CAP_TAU)
    elapsed = max(0.0, float(round_id) - GREEDY_CAP_WARM_ROUNDS)
    return float(GREEDY_CAP_MIN + (
        GREEDY_CAP_MAX - GREEDY_CAP_MIN
    ) * np.exp(-elapsed / GREEDY_CAP_TAU))


class ClientState:
    def __init__(self, client_id):
        self.client_id = int(client_id)
        self.codes = []
        self.P = np.zeros((0, 0), dtype=np.float64)

        # Residual predictor. Its target is r_new estimated from a mixed probe,
        # never the complete mixed directional derivative.
        self.rls_A = RIDGE_LAMBDA * np.eye(PRED_DIM, dtype=np.float64)
        self.rls_b = np.zeros(PRED_DIM, dtype=np.float64)
        self.rls_samples = 0
        self.rls_sigma2 = RIDGE_SIGMA2
        self.recent_errors = deque(maxlen=32)
        self.measurement_rows = deque(maxlen=32)
        self.measurement_seed_rows = deque(maxlen=32)

        self.last_round = 0
        self.total_steps = 0
        self.evictions = 0
        self.audits = 0
        self.last_audit_step = -1
        self.last_admission_step = -CODE_ADMISSION_COOLDOWN

        self.history_trust = 1.0
        self.innovation_skill = 0.0
        self.identification_need = 1.0
        self.history_audit_nis = deque(maxlen=32)
        self.innovation_advantages = deque(maxlen=PREDICTOR_WINDOW)
        self.innovation_positive = deque(maxlen=PREDICTOR_WINDOW)
        self.signal_snr = deque(maxlen=SIGNAL_WINDOW)
        self.signal_confidence = 0.0
        self.greedy_decisions = deque(maxlen=50)
        self.predictor_good_streak = 0
        self.predictor_bad_streak = 0

        # A fixed per-client feature unit is established once. This keeps old
        # code features and new predictor inputs in the same units.
        self.feature_scale = 1.0
        self.feature_scale_set = False
        self.cache_values = np.zeros((FEATURE_DIM, IN_COORDS), dtype=np.float64)
        self.cache_valid = False
        self.cache_last_round = 0

    # ---------------------------------------------------------------- cache
    def cache_confidence(self, round_number):
        gap = max(0, int(round_number) - self.cache_last_round)
        if not self.cache_valid or gap > CACHE_STALE_ROUNDS:
            return 0.0, True
        if gap >= 1:
            return CACHE_STALE_CONFIDENCE, False
        return CACHE_FRESH_CONFIDENCE, False

    def set_cache(self, values, round_number):
        values = np.asarray(values, dtype=np.float64)
        if values.shape != self.cache_values.shape:
            raise ValueError("activation cache shape mismatch")
        self.cache_values = values.copy()
        self.cache_valid = bool(
            np.all(np.isfinite(values)) and np.any(np.abs(values) > 0)
        )
        self.cache_last_round = int(round_number)

    def set_feature_scale(self, scale):
        scale = abs(_finite(scale, 1.0))
        if scale < FEATURE_SCALE_FLOOR:
            scale = 1.0
        if not self.feature_scale_set:
            self.feature_scale = scale
            self.feature_scale_set = True
        return self.feature_scale

    # ------------------------------------------------------------ cross-round
    def drift(self, round_number):
        gap = max(0, int(round_number) - self.last_round)
        if not gap:
            return
        decay = np.exp(-gap / MEAN_DECAY_TAU)
        for code in self.codes:
            code["age"] += gap
            code["mean"] *= decay
        if self.codes:
            self.P = self.P + Q_PROCESS_PER_ROUND * gap * np.eye(len(self.codes))
            self._sync_code_variances()
        self.history_trust = max(
            0.0, self.history_trust * np.exp(-gap * HISTORY_TRUST_DECAY / 100.0)
        )
        self.identification_need = max(
            self.identification_need, min(1.0, 1.0 - self.history_trust)
        )
        self.last_round = int(round_number)

    # ----------------------------------------------------------- history gate
    def history_coefficients(self, rho, gamma, epsilons,
                             history_trust=None, identification_need=None):
        k = len(self.codes)
        if not k:
            return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0)
        trust = self.history_trust if history_trust is None else float(history_trust)
        need = self.identification_need if identification_need is None else float(identification_need)
        sd = np.sqrt(np.clip([c["var"] for c in self.codes], 1e-12, None))
        reliability = 1.0 / (1.0 + sd / np.sqrt(PRIOR_VAR_H))
        decay = np.exp(-np.asarray([c["age"] for c in self.codes]) / AGE_TAU)
        raw = np.asarray([c["mean"] for c in self.codes]) / (sd + 1e-6)
        raw = np.clip(raw * reliability * decay, -W_CLIP, W_CLIP)
        norm = np.sqrt(float(raw @ raw) + 1e-12)
        w = raw / norm if norm > 0 else np.zeros(k, dtype=np.float64)
        b = np.clip(sd / np.sqrt(PRIOR_VAR_H), 0.0, 1.0) / np.sqrt(k)
        eps = np.asarray(epsilons, dtype=np.float64)
        a = float(rho) * np.clip(trust, 0.0, 1.0) * w
        a += float(gamma) * np.clip(need, 0.0, 1.0) * eps * b
        return w, b, a, sd

    def history_prediction(self, coefficients):
        if not self.codes:
            return 0.0
        return float(
            np.asarray(coefficients)
            @ np.asarray([c["mean"] for c in self.codes])
        )

    # --------------------------------------------------------- residual RLS
    def predictor_features(self, phi_q, age_norm=0.0, unc_norm=0.0):
        x = np.zeros(PRED_DIM, dtype=np.float64)
        x[:FEATURE_DIM] = np.asarray(phi_q, dtype=np.float64)
        x[FEATURE_DIM] = np.clip(_finite(age_norm), 0.0, 10.0)
        x[FEATURE_DIM + 1] = np.clip(_finite(unc_norm), 0.0, 10.0)
        return x

    def predict_residual(self, candidates, age_norm=0.0, unc_norm=0.0):
        X = np.asarray(candidates, dtype=np.float64)
        Xfull = np.zeros((len(X), PRED_DIM), dtype=np.float64)
        Xfull[:, :FEATURE_DIM] = X
        Xfull[:, FEATURE_DIM] = np.clip(_finite(age_norm), 0.0, 10.0)
        Xfull[:, FEATURE_DIM + 1] = np.clip(_finite(unc_norm), 0.0, 10.0)
        if self.rls_samples < RIDGE_MIN_SAMPLES:
            return np.zeros(len(Xfull)), np.full(len(Xfull), np.sqrt(PRIOR_VAR_R))
        try:
            Ainv = np.linalg.solve(
                self.rls_A + 1e-8 * np.eye(PRED_DIM), np.eye(PRED_DIM)
            )
            theta = Ainv @ self.rls_b
            prediction = Xfull @ theta
            variance = np.einsum("ij,jk,ik->i", Xfull, Ainv, Xfull)
            sd = np.sqrt(np.clip(self.rls_sigma2 * variance, 0.0, PRIOR_VAR_R))
            return (
                np.nan_to_num(prediction),
                np.nan_to_num(sd, nan=np.sqrt(PRIOR_VAR_R),
                              posinf=np.sqrt(PRIOR_VAR_R), neginf=0.0),
            )
        except np.linalg.LinAlgError:
            return np.zeros(len(X)), np.full(len(X), np.sqrt(PRIOR_VAR_R))

    # Compatibility name used by old callers.
    def predict(self, candidates, age_norm=0.0, unc_norm=0.0):
        return self.predict_residual(candidates, age_norm, unc_norm)

    def rls_observe(self, x, target, predicted, noise_var=R_OBS):
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (PRED_DIM,) or not np.all(np.isfinite(x)):
            return None
        target = _finite(target)
        predicted = _finite(predicted)
        weight = min(10.0, 1.0 / max(float(noise_var), 1e-4))
        self.rls_A = RIDGE_FORGET * self.rls_A + weight * np.outer(x, x)
        self.rls_b = RIDGE_FORGET * self.rls_b + weight * x * target
        self.rls_samples += 1
        error = target - predicted
        self.recent_errors.append(float(error))
        self.rls_sigma2 = 0.99 * self.rls_sigma2 + 0.01 * min(error * error, PRIOR_VAR_R)
        return float(error)

    def observe_innovation_quality(self, history_error, full_error,
                                   exploratory, valid_features):
        if not exploratory or not valid_features:
            return None
        e_h = float(history_error) ** 2
        e_f = float(full_error) ** 2
        advantage = e_h - e_f
        self.innovation_advantages.append(advantage)
        self.innovation_positive.append(int(advantage > INNOVATION_ADV_MARGIN))
        if len(self.innovation_advantages) < PREDICTOR_MIN_EXPLORATION:
            return dict(advantage=advantage, mean_advantage=None,
                        positive_fraction=None, status="warming")
        mean_advantage = float(np.mean(self.innovation_advantages))
        positive_fraction = float(np.mean(self.innovation_positive))
        good = mean_advantage > INNOVATION_ADV_MARGIN and positive_fraction >= 0.60
        bad = mean_advantage <= INNOVATION_ADV_MARGIN or positive_fraction < 0.40
        if good:
            self.predictor_good_streak += 1
            self.predictor_bad_streak = 0
        elif bad:
            self.predictor_bad_streak += 1
            self.predictor_good_streak = 0
        if self.predictor_bad_streak >= PREDICTOR_BAD_STREAK:
            self.innovation_skill = max(0.0, self.innovation_skill - PREDICTOR_GATE_STEP)
            self.predictor_bad_streak = 0
        elif self.predictor_good_streak >= PREDICTOR_GOOD_STREAK:
            self.innovation_skill = min(1.0, self.innovation_skill + PREDICTOR_GATE_STEP)
            self.predictor_good_streak = 0
        return dict(
            advantage=advantage, mean_advantage=mean_advantage,
            positive_fraction=positive_fraction,
            status="useful" if good else "unreliable",
        )

    def observe_signal_confidence(self, actual_increment, noise_var,
                                  exploratory, valid_features):
        """Update a robust signal-confidence estimate from random probes only."""
        if not exploratory or not valid_features:
            return None
        noise_sd = np.sqrt(max(float(noise_var), 1e-8))
        snr = abs(_finite(actual_increment)) / noise_sd
        self.signal_snr.append(float(np.clip(snr, 0.0, 10.0)))
        if len(self.signal_snr) < SIGNAL_MIN_SAMPLES:
            self.signal_confidence = 0.0
            return dict(snr=snr, median_snr=None, confidence=0.0,
                        status="warming")
        median_snr = float(np.median(self.signal_snr))
        self.signal_confidence = float(np.clip(
            (median_snr - SIGNAL_SNR_FLOOR) / SIGNAL_SNR_SCALE,
            0.0, 1.0
        ))
        return dict(snr=snr, median_snr=median_snr,
                    confidence=self.signal_confidence, status="ready")

    def record_greedy_decision(self, used):
        self.greedy_decisions.append(int(bool(used)))

    def recent_greedy_fraction(self):
        if not self.greedy_decisions:
            return 0.0
        return float(np.mean(self.greedy_decisions))

    def decaytrust_greedy_probability(self, round_id, cache_confidence,
                                      eligible):
        cap = greedy_probability_cap(round_id)
        if not eligible:
            return 0.0, cap, "ineligible"
        skill = float(np.clip(self.innovation_skill, 0.0, 1.0))
        signal = float(np.clip(self.signal_confidence, 0.0, 1.0))
        cache = float(np.clip(cache_confidence, 0.0, 1.0))
        return cap * skill * signal * cache, cap, "evidence_weighted"

    def observe_history_audit(self, innovation, innovation_variance):
        nis = float(innovation) ** 2 / max(float(innovation_variance), 1e-8)
        self.history_audit_nis.append(nis)
        if nis > HISTORY_TRUST_BAD_NIS:
            self.history_trust = max(0.0, self.history_trust - HISTORY_TRUST_DECAY)
        elif nis < HISTORY_TRUST_GOOD_NIS:
            self.history_trust = min(1.0, self.history_trust + HISTORY_TRUST_RECOVERY)
        self.last_audit_step = self.total_steps
        self.refresh_identification_need()
        return float(nis)

    def refresh_identification_need(self):
        if self.codes:
            uncertainty = min(
                1.0,
                float(np.trace(self.P))
                / max(len(self.codes) * PRIOR_VAR_H, 1e-12),
            )
        else:
            uncertainty = 1.0
        bad_audit = 0.0
        if self.history_audit_nis:
            bad_audit = min(
                1.0,
                float(np.mean(self.history_audit_nis)) / HISTORY_TRUST_BAD_NIS,
            )
        self.identification_need = float(np.clip(max(
            uncertainty / max(IDENTIFICATION_NEED_UNCERTAINTY, 1e-8),
            (1.0 - self.history_trust) / max(IDENTIFICATION_NEED_BAD_AUDIT, 1e-8),
            bad_audit,
        ), 0.0, 1.0))
        return self.identification_need

    def predictor_allows_greedy(self):
        return (
            self.rls_samples >= RIDGE_MIN_SAMPLES
            and self.innovation_skill >= PREDICTOR_GREEDY_MIN_GATE
        )

    # -------------------------------------------------------- audit selection
    def audit_coefficients(self, base_coefficients=None):
        k = len(self.codes)
        if not k:
            return np.zeros(0), 0.0, "empty"
        options = []
        if base_coefficients is not None and len(base_coefficients) == k:
            base = np.asarray(base_coefficients, dtype=np.float64)
            if np.linalg.norm(base) > 0:
                options.append((base, "trusted_history"))
                variance = np.sqrt(np.clip(np.diag(self.P), 0.0, None))
                for sign in (-1.0, 1.0):
                    idx = int(np.argmax(variance))
                    options.append((
                        base + sign * 0.5 * np.eye(k)[idx],
                        "mean_plus_uncertain",
                    ))
        for i in np.argsort(np.diag(self.P))[::-1][:min(k, 3)]:
            e = np.zeros(k, dtype=np.float64)
            e[int(i)] = 1.0
            options.extend([(e, "uncertain_coordinate"), (-e, "uncertain_coordinate")])
        signs = np.asarray([1.0 if i % 2 == 0 else -1.0 for i in range(k)])
        options.append((signs, "balanced_sign"))
        best = None
        for raw, label in options:
            norm = np.linalg.norm(raw)
            if norm == 0:
                continue
            a = raw / norm
            info = 0.5 * np.log1p(float(a @ self.P @ a) / max(R_OBS, 1e-8))
            mean = abs(self.history_prediction(a))
            utility = info + 0.10 * mean / (
                1.0 + np.sqrt(float(a @ self.P @ a))
            )
            if best is None or utility > best[0]:
                best = (utility, a, info, label)
        if best is None:
            return np.zeros(k), 0.0, "zero"
        return best[1], float(best[2]), best[3]

    # --------------------------------------------------------------- lifecycle
    def touch_history(self, coefficients, audited=False):
        coefficients = np.asarray(coefficients, dtype=np.float64)
        for i, code in enumerate(self.codes):
            if i >= len(coefficients) or abs(coefficients[i]) <= 1e-10:
                continue
            code["last_used_step"] = int(self.total_steps)
            code["use_count"] = int(code.get("use_count", 0)) + 1
            if audited:
                code["last_audited_step"] = int(self.total_steps)
                code["audit_count"] = int(code.get("audit_count", 0)) + 1

    def admit_code(self, feature, innovation, feature_valid=True,
                   residual_valid=False):
        if not feature_valid or not residual_valid:
            return False, "feature_or_evidence_invalid"
        vector = np.asarray(feature, dtype=np.float64)
        norm = float(np.linalg.norm(vector))
        if norm <= FEATURE_SCALE_FLOOR or not np.all(np.isfinite(vector)):
            return False, "zero_feature"
        if self.total_steps - self.last_admission_step < CODE_ADMISSION_COOLDOWN:
            return False, "admission_cooldown"
        if float(innovation) < CODE_ADMISSION_MIN_INNOVATION:
            return False, "insufficient_innovation"
        if len(self.codes) >= K and self._eviction_index() is None:
            return False, "minimum_lifetime"
        if self.codes:
            existing = np.asarray([c["feature"] for c in self.codes], dtype=np.float64)
            denom = np.linalg.norm(existing, axis=1) * norm
            corr = np.divide(existing @ vector, denom,
                             out=np.zeros(len(existing)), where=denom > 0)
            if len(corr) and float(np.max(np.abs(corr))) > CODE_ADMISSION_MAX_ABS_CORRELATION:
                return False, "redundant_feature"
        return True, "novel_feature_with_residual_evidence"

    # -------------------------------------------------------------- Kalman
    def kalman_observe(self, coeffs, y, has_new=False, new_prior_mean=0.0,
                       new_prior_var=PRIOR_VAR_R, new_seed=None,
                       obs_noise=R_OBS):
        k = len(self.codes)
        n = k + int(has_new)
        if len(coeffs) != n:
            raise ValueError("observation row dimension mismatch")
        x = np.asarray(
            [c["mean"] for c in self.codes]
            + ([new_prior_mean] if has_new else []),
            dtype=np.float64,
        )
        P = np.zeros((n, n), dtype=np.float64)
        if k:
            P[:k, :k] = self.P
        if has_new:
            if new_seed is None:
                raise ValueError("new_seed required for augmented observation")
            P[k, k] = max(float(new_prior_var), KALMAN_JITTER)
        A = np.asarray(coeffs, dtype=np.float64)
        noise = max(float(obs_noise), 1e-8)
        S = float(A @ P @ A.T + noise)
        if not np.isfinite(S) or S <= 0:
            raise FloatingPointError("nonfinite Kalman innovation variance")
        gain = (P @ A.T) / S
        innovation = float(y - A @ x)
        x = x + gain * innovation
        J = np.eye(n) - np.outer(gain, A)
        P = J @ P @ J.T + noise * np.outer(gain, gain)
        P = 0.5 * (P + P.T)
        smallest = float(np.linalg.eigvalsh(P).min()) if n else 0.0
        if smallest < 0:
            P += (-smallest + KALMAN_JITTER) * np.eye(n)
            smallest = float(np.linalg.eigvalsh(P).min())
        for i, code in enumerate(self.codes):
            code["mean"] = float(x[i])
        self.P = P[:k, :k].copy()
        self._sync_code_variances()

        padded = np.zeros(K + 1, dtype=np.float64)
        padded[:n] = A
        self.measurement_rows.append(padded)
        seed_row = np.full(K + 1, -1, dtype=np.int64)
        active = [int(c["seed"]) for c in self.codes]
        if has_new:
            active.append(int(new_seed))
        seed_row[:len(active)] = np.asarray(active, dtype=np.int64)
        self.measurement_seed_rows.append(seed_row)
        return dict(
            innovation=innovation, S=S, min_eig=smallest,
            posterior_trace=float(np.trace(P)),
            new_mean=float(x[k]) if has_new else None,
            new_var=float(max(P[k, k], KALMAN_JITTER)) if has_new else None,
            full_P=P,
        )

    # ------------------------------------------------------- insert / evict
    def insert(self, seed, feature, mean, var, full_P, round_number,
               local_step, reason="new_direction", global_step=None):
        k = len(self.codes)
        evict = self._eviction_index() if k >= K else None
        if k >= K and evict is None:
            return None, self.P
        record = None
        if evict is not None:
            old = self.codes[evict]
            record = dict(
                client_id=self.client_id, round=int(round_number),
                local_step=int(local_step), evicted_seed=int(old["seed"]),
                inserted_seed=int(seed),
                eviction_reason=str(old.get("evict_reason", reason)),
                posterior_before=[float(c["mean"]) for c in self.codes],
                posterior_after=[],
            )
        keep = [i for i in range(k) if i != evict] if evict is not None else list(range(k))
        P = np.asarray(full_P, dtype=np.float64)
        if P.shape != (k + 1, k + 1):
            raise ValueError("full covariance must include the temporary new direction")
        order = keep + [k]
        self.P = P[np.ix_(order, order)]
        self.codes = [dict(self.codes[i]) for i in keep]
        self.codes.append(dict(
            seed=int(seed), feature=np.asarray(feature, dtype=np.float64),
            mean=float(mean), var=float(var), age=0.0, audits=0,
            audit_count=0, use_count=0,
            born_step=int(self.total_steps if global_step is None else global_step),
            last_used_step=-1, last_audited_step=-1,
        ))
        self.last_admission_step = int(self.total_steps)
        self._sync_code_variances()
        if record:
            record["posterior_after"] = [float(c["mean"]) for c in self.codes]
            self.evictions += 1
        return record, self.P

    def _eviction_index(self):
        if not self.codes:
            return None
        eligible = [
            i for i, code in enumerate(self.codes)
            if self.total_steps - int(code.get("born_step", 0)) >= CODE_MIN_LIFETIME
        ]
        if not eligible:
            return None
        features = np.asarray([c["feature"] for c in self.codes], dtype=np.float64)
        norms = np.linalg.norm(features, axis=1)
        denom = np.outer(norms, norms)
        corr = np.divide(features @ features.T, denom,
                         out=np.zeros_like(denom), where=denom > 0)
        corr = np.abs(np.clip(corr, -1.0, 1.0))
        np.fill_diagonal(corr, -1.0)
        redundancy = corr.max(axis=1)
        sd = np.sqrt(np.clip(np.diag(self.P), 0.0, None))
        reliability = 1.0 / (1.0 + sd / np.sqrt(PRIOR_VAR_H))
        age = np.asarray([c.get("age", 0.0) for c in self.codes], dtype=np.float64)
        max_age = max(float(age.max()), 1.0)
        recent = np.asarray([c.get("last_used_step", -1) for c in self.codes], dtype=np.float64)
        recent = np.clip((recent + 1.0) / max(float(self.total_steps), 1.0), 0.0, 1.0)
        uses = np.asarray([c.get("use_count", 0) for c in self.codes], dtype=np.float64)
        score = (
            reliability - EVICT_REDUNDANCY * redundancy
            - EVICT_AGE * age / max_age
            - EVICT_UNCERTAINTY * sd / np.sqrt(PRIOR_VAR_H)
            + EVICT_RECENCY * recent + 0.02 * np.log1p(uses)
        )
        masked = np.full(len(score), np.inf)
        masked[eligible] = score[eligible]
        index = int(np.argmin(masked))
        self.codes[index]["evict_reason"] = (
            f"lowest_lifecycle_score(reliability={reliability[index]:.4f},"
            f"redundancy={redundancy[index]:.4f},age={age[index]:.0f},"
            f"last_used={self.codes[index].get('last_used_step', -1)})"
        )
        return index

    # -------------------------------------------------------------- audits
    def should_audit(self):
        k = len(self.codes)
        if k < AUDIT_MIN_CODES:
            return False, "too_few_codes"
        if self.total_steps < AUDIT_BOOTSTRAP_STEPS and self.total_steps % AUDIT_BOOTSTRAP_EVERY == 0:
            return True, "bootstrap"
        if self.total_steps > 0 and self.total_steps % AUDIT_FIXED_PERIOD == 0:
            return True, "fixed_period"
        # Identification-need triggers use a separate, coarser grid. This
        # raises audit frequency only when uncertainty or repeated audit
        # failures justify it, while the fixed 10-step audit remains the
        # guaranteed baseline.
        if self.total_steps % max(2, AUDIT_FIXED_PERIOD // 2) == 0:
            self.refresh_identification_need()
            if self.identification_need >= 0.75:
                return True, "identification_need"
            if self.history_audit_nis:
                if float(np.mean(self.history_audit_nis)) > AUDIT_ERROR_RATIO * 2.0:
                    return True, "audit_error"
        return False, "none"

    def _sync_code_variances(self):
        if len(self.codes) != self.P.shape[0]:
            raise ValueError("codebook and covariance dimensions disagree")
        for i, code in enumerate(self.codes):
            code["var"] = float(max(self.P[i, i], KALMAN_JITTER))

    def measurement_rank(self):
        if not self.codes or not self.measurement_rows:
            return 0
        positions = {int(c["seed"]): i for i, c in enumerate(self.codes)}
        rows = []
        for row, seeds in zip(self.measurement_rows, self.measurement_seed_rows):
            mapped = np.zeros(len(self.codes), dtype=np.float64)
            matched = False
            for coeff, seed in zip(row, seeds):
                index = positions.get(int(seed))
                if index is not None:
                    mapped[index] += float(coeff)
                    matched = True
            if matched:
                rows.append(mapped)
        return effective_rank(rows)

    def history_features(self):
        if not self.codes:
            return np.zeros((0, FEATURE_DIM), dtype=np.float64)
        return np.asarray([c["feature"] for c in self.codes], dtype=np.float64)

    # ------------------------------------------------------------- persistence
    def state_dict(self):
        return dict(
            client_id=np.asarray(self.client_id, dtype=np.int64),
            seeds=np.asarray([c["seed"] for c in self.codes], dtype=np.int64),
            features=np.asarray([c["feature"] for c in self.codes], dtype=np.float64).reshape(-1, FEATURE_DIM),
            means=np.asarray([c["mean"] for c in self.codes], dtype=np.float64),
            variances=np.asarray([c["var"] for c in self.codes], dtype=np.float64),
            ages=np.asarray([c["age"] for c in self.codes], dtype=np.float64),
            audits=np.asarray([c.get("audit_count", 0) for c in self.codes], dtype=np.float64),
            use_counts=np.asarray([c.get("use_count", 0) for c in self.codes], dtype=np.float64),
            last_used_steps=np.asarray([c.get("last_used_step", -1) for c in self.codes], dtype=np.float64),
            last_audited_steps=np.asarray([c.get("last_audited_step", -1) for c in self.codes], dtype=np.float64),
            born_steps=np.asarray([c.get("born_step", 0) for c in self.codes], dtype=np.float64),
            P=self.P.copy(), rls_A=self.rls_A.copy(), rls_b=self.rls_b.copy(),
            rls_samples=np.asarray(self.rls_samples, dtype=np.int64),
            rls_sigma2=np.asarray(self.rls_sigma2, dtype=np.float64),
            recent_errors=np.asarray(self.recent_errors, dtype=np.float64),
            measurement_rows=np.asarray(self.measurement_rows, dtype=np.float64).reshape(-1, K + 1)
            if self.measurement_rows else np.zeros((0, K + 1)),
            measurement_seed_rows=np.asarray(self.measurement_seed_rows, dtype=np.int64).reshape(-1, K + 1)
            if self.measurement_seed_rows else np.full((0, K + 1), -1, dtype=np.int64),
            last_round=np.asarray(self.last_round, dtype=np.int64),
            total_steps=np.asarray(self.total_steps, dtype=np.int64),
            evictions=np.asarray(self.evictions, dtype=np.int64),
            audits_total=np.asarray(self.audits, dtype=np.int64),
            last_audit_step=np.asarray(self.last_audit_step, dtype=np.int64),
            last_admission_step=np.asarray(self.last_admission_step, dtype=np.int64),
            history_trust=np.asarray(self.history_trust, dtype=np.float64),
            innovation_skill=np.asarray(self.innovation_skill, dtype=np.float64),
            identification_need=np.asarray(self.identification_need, dtype=np.float64),
            history_audit_nis=np.asarray(self.history_audit_nis, dtype=np.float64),
            innovation_advantages=np.asarray(self.innovation_advantages, dtype=np.float64),
            innovation_positive=np.asarray(self.innovation_positive, dtype=np.float64),
            signal_snr=np.asarray(self.signal_snr, dtype=np.float64),
            signal_confidence=np.asarray(self.signal_confidence, dtype=np.float64),
            greedy_decisions=np.asarray(self.greedy_decisions, dtype=np.float64),
            predictor_good_streak=np.asarray(self.predictor_good_streak, dtype=np.int64),
            predictor_bad_streak=np.asarray(self.predictor_bad_streak, dtype=np.int64),
            feature_scale=np.asarray(self.feature_scale, dtype=np.float64),
            feature_scale_set=np.asarray(int(self.feature_scale_set), dtype=np.int64),
            cache_values=self.cache_values.copy(),
            cache_valid=np.asarray(int(self.cache_valid), dtype=np.int64),
            cache_last_round=np.asarray(self.cache_last_round, dtype=np.int64),
        )

    @classmethod
    def from_state_dict(cls, data):
        state = cls(int(np.asarray(data["client_id"]).item()))
        seeds = np.asarray(data["seeds"], dtype=np.int64)
        features = np.asarray(data["features"], dtype=np.float64).reshape(-1, FEATURE_DIM)
        means, variances = data["means"], data["variances"]
        ages = data["ages"]
        audits = data.get("audits", np.zeros(len(seeds)))
        uses = data.get("use_counts", np.zeros(len(seeds)))
        last_used = data.get("last_used_steps", np.full(len(seeds), -1))
        last_audited = data.get("last_audited_steps", np.full(len(seeds), -1))
        born = data.get("born_steps", np.zeros(len(seeds)))
        for i, seed in enumerate(seeds):
            state.codes.append(dict(
                seed=int(seed), feature=features[i].copy(), mean=float(means[i]),
                var=float(variances[i]), age=float(ages[i]),
                audits=int(audits[i]), audit_count=int(audits[i]),
                use_count=int(uses[i]), last_used_step=int(last_used[i]),
                last_audited_step=int(last_audited[i]), born_step=int(born[i]),
            ))
        k = len(seeds)
        state.P = np.asarray(data["P"], dtype=np.float64).reshape(k, k) if k else np.zeros((0, 0))
        state.rls_A = np.asarray(data["rls_A"], dtype=np.float64)
        state.rls_b = np.asarray(data["rls_b"], dtype=np.float64)
        state.rls_samples = int(np.asarray(data["rls_samples"]).item())
        state.rls_sigma2 = float(np.asarray(data["rls_sigma2"]).item())
        state.recent_errors = deque(np.asarray(data.get("recent_errors", []), dtype=np.float64).tolist(), maxlen=32)
        state.measurement_rows = deque(np.asarray(data.get("measurement_rows", np.zeros((0, K + 1))), dtype=np.float64).reshape(-1, K + 1), maxlen=32)
        state.measurement_seed_rows = deque(np.asarray(data.get("measurement_seed_rows", np.full((0, K + 1), -1)), dtype=np.int64).reshape(-1, K + 1), maxlen=32)
        state.last_round = int(np.asarray(data["last_round"]).item())
        state.total_steps = int(np.asarray(data["total_steps"]).item())
        state.evictions = int(np.asarray(data["evictions"]).item())
        state.audits = int(np.asarray(data["audits_total"]).item())
        state.last_audit_step = int(np.asarray(data.get("last_audit_step", -1)).item())
        state.last_admission_step = int(np.asarray(data.get("last_admission_step", -CODE_ADMISSION_COOLDOWN)).item())
        state.history_trust = float(np.asarray(data.get("history_trust", 1.0)).item())
        state.innovation_skill = float(np.asarray(data.get("innovation_skill", 0.0)).item())
        state.identification_need = float(np.asarray(data.get("identification_need", 1.0)).item())
        state.history_audit_nis = deque(np.asarray(data.get("history_audit_nis", []), dtype=np.float64).tolist(), maxlen=32)
        state.innovation_advantages = deque(np.asarray(data.get("innovation_advantages", []), dtype=np.float64).tolist(), maxlen=PREDICTOR_WINDOW)
        state.innovation_positive = deque(np.asarray(data.get("innovation_positive", []), dtype=np.float64).tolist(), maxlen=PREDICTOR_WINDOW)
        state.signal_snr = deque(np.asarray(data.get("signal_snr", []), dtype=np.float64).tolist(), maxlen=SIGNAL_WINDOW)
        state.signal_confidence = float(np.asarray(data.get("signal_confidence", 0.0)).item())
        state.greedy_decisions = deque(np.asarray(data.get("greedy_decisions", []), dtype=np.float64).tolist(), maxlen=50)
        state.predictor_good_streak = int(np.asarray(data.get("predictor_good_streak", 0)).item())
        state.predictor_bad_streak = int(np.asarray(data.get("predictor_bad_streak", 0)).item())
        state.feature_scale = float(np.asarray(data.get("feature_scale", 1.0)).item())
        state.feature_scale_set = bool(int(np.asarray(data.get("feature_scale_set", 0)).item()))
        state.cache_values = np.asarray(data.get("cache_values", state.cache_values), dtype=np.float64)
        state.cache_valid = bool(int(np.asarray(data.get("cache_valid", 0)).item()))
        state.cache_last_round = int(np.asarray(data.get("cache_last_round", 0)).item())
        state._sync_code_variances()
        return state


def n_order(matrix):
    return int(np.asarray(matrix).shape[0])
