"""Per-client codebook, augmented Bayesian state, damped-ridge predictor.

No full-length FP32 history vector is stored: only seeds, 64-dim features,
coefficients and small (<=9x9 / 66x66) matrices. The observation model is

    s_t / c_t ~= a_1 h_1 + ... + a_K h_K + beta * eps_new * r_new

with r_new explicitly augmented (not folded into observation noise). The
covariance update uses the Joseph form so it stays symmetric and PSD.
"""
from collections import deque

import numpy as np

from bfic_config import (K, FEATURE_DIM, PRIOR_VAR_H, PRIOR_VAR_R, R_OBS,
                         Q_PROCESS_PER_ROUND, MEAN_DECAY_TAU, W_CLIP, AGE_TAU,
                         KALMAN_JITTER, RIDGE_LAMBDA, RIDGE_FORGET,
                         RIDGE_MIN_SAMPLES, RIDGE_SIGMA2, AUDIT_MIN_CODES,
                         AUDIT_BOOTSTRAP_STEPS, AUDIT_BOOTSTRAP_EVERY,
                         AUDIT_PERIOD, AUDIT_TRACE_RATIO, AUDIT_RANK_GAP,
                         AUDIT_ERROR_RATIO, EVICT_REDUNDANCY, EVICT_AGE,
                         EVICT_UNCERTAINTY, EVICT_RECENCY, CACHE_STALE_ROUNDS,
                         CACHE_STALE_CONFIDENCE, CACHE_FRESH_CONFIDENCE, IN_COORDS)
from bfic_features import effective_rank

PRED_DIM = FEATURE_DIM + 2  # functional feature + age + posterior uncertainty


class ClientState:
    def __init__(self, client_id):
        self.client_id = int(client_id)
        self.codes = []                       # seed, feature, mean, var, age, audits, last_step
        self.P = np.zeros((0, 0), dtype=np.float64)
        self.rls_A = RIDGE_LAMBDA * np.eye(PRED_DIM, dtype=np.float64)
        self.rls_b = np.zeros(PRED_DIM, dtype=np.float64)
        self.rls_samples = 0
        self.rls_sigma2 = RIDGE_SIGMA2
        self.recent_errors = deque(maxlen=32)
        self.measurement_rows = deque(maxlen=32)
        self.error_scale = 1.0
        self.last_round = 0
        self.total_steps = 0
        self.evictions = 0
        self.audits = 0
        self.cache_values = np.zeros((FEATURE_DIM, IN_COORDS), dtype=np.float64)
        self.cache_valid = False
        self.cache_last_round = 0
        self.cache_confidence_current = 0.0

    def cache_confidence(self, round_number):
        """Return (confidence, stale). Stale -> random candidate selection."""
        gap = max(0, int(round_number) - self.cache_last_round)
        if not self.cache_valid or gap > CACHE_STALE_ROUNDS:
            return 0.0, True
        if gap >= 1:
            return CACHE_STALE_CONFIDENCE, False
        return CACHE_FRESH_CONFIDENCE, False

    def set_cache(self, values, round_number):
        self.cache_values = np.asarray(values, dtype=np.float64).copy()
        self.cache_valid = bool(np.any(np.abs(self.cache_values) > 0))
        self.cache_last_round = int(round_number)
        self.cache_confidence_current = 1.0

    # ---------------- cross-round drift ----------------
    def drift(self, round_number):
        gap = max(0, int(round_number) - self.last_round)
        if gap:
            decay = np.exp(-gap / MEAN_DECAY_TAU)
            for code in self.codes:
                code["age"] += gap
                code["mean"] *= decay
            k = len(self.codes)
            if k:
                self.P = self.P + Q_PROCESS_PER_ROUND * gap * np.eye(k)
            self.last_round = int(round_number)

    # ---------------- history exploitation / identification ----------------
    def history_coefficients(self, rho, gamma, epsilons):
        k = len(self.codes)
        if k == 0:
            return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0)
        sd = np.sqrt(np.clip([c["var"] for c in self.codes], 1e-12, None))
        reliability = 1.0 / (1.0 + sd / np.sqrt(PRIOR_VAR_H))
        decay = np.exp(-np.asarray([c["age"] for c in self.codes]) / AGE_TAU)
        raw = np.asarray([c["mean"] for c in self.codes]) / (sd + 1e-6)
        raw = np.clip(raw * reliability * decay, -W_CLIP, W_CLIP)
        w = raw / np.sqrt(float(raw @ raw) + 1e-12)
        b = np.clip(sd / np.sqrt(PRIOR_VAR_H), 0.0, 1.0) / np.sqrt(k)
        eps = np.asarray(epsilons, dtype=np.float64)
        a = rho * w + gamma * eps * b
        return w, b, a, sd

    # ---------------- predictor ----------------
    def predictor_features(self, phi_q, age_norm=0.0, unc_norm=0.0):
        x = np.zeros(PRED_DIM, dtype=np.float64)
        x[:FEATURE_DIM] = np.asarray(phi_q, dtype=np.float64)
        x[FEATURE_DIM] = float(np.clip(age_norm, 0.0, 10.0))
        x[FEATURE_DIM + 1] = float(np.clip(unc_norm, 0.0, 10.0))
        return x

    def predict(self, candidates, age_norm=0.0, unc_norm=0.0):
        """Return (d_hat, sd) for the 100 candidate feature rows."""
        X = np.asarray(candidates, dtype=np.float64)
        Xfull = np.zeros((len(X), PRED_DIM), dtype=np.float64)
        Xfull[:, :FEATURE_DIM] = X
        Xfull[:, FEATURE_DIM] = float(np.clip(age_norm, 0.0, 10.0))
        Xfull[:, FEATURE_DIM + 1] = float(np.clip(unc_norm, 0.0, 10.0))
        if self.rls_samples < RIDGE_MIN_SAMPLES:
            return np.zeros(len(Xfull)), np.full(len(Xfull), np.sqrt(PRIOR_VAR_R))
        try:
            A = self.rls_A + 1e-8 * np.eye(PRED_DIM)
            Ainv = np.linalg.solve(A, np.eye(PRED_DIM))
            theta = Ainv @ self.rls_b
            d_hat = Xfull @ theta
            var = np.einsum("ij,jk,ik->i", Xfull, Ainv, Xfull)
            sd = np.sqrt(np.clip(self.rls_sigma2 * var, 0.0, PRIOR_VAR_R))
            sd = np.nan_to_num(sd, nan=np.sqrt(PRIOR_VAR_R),
                               posinf=np.sqrt(PRIOR_VAR_R), neginf=0.0)
            return np.nan_to_num(d_hat, nan=0.0, posinf=0.0, neginf=0.0), sd
        except np.linalg.LinAlgError:
            return np.zeros(len(X)), np.full(len(X), np.sqrt(PRIOR_VAR_R))

    def rls_observe(self, x, y, predicted):
        self.rls_A = RIDGE_FORGET * self.rls_A + np.outer(x, x)
        self.rls_b = RIDGE_FORGET * self.rls_b + x * y
        self.rls_samples += 1
        error = float(y - predicted)
        self.recent_errors.append(error)
        self.rls_sigma2 = 0.99 * self.rls_sigma2 + 0.01 * error * error
        self.error_scale = 0.99 * self.error_scale + 0.01 * abs(error)
        return error

    # ---------------- augmented Kalman observation ----------------
    def kalman_observe(self, coeffs, y, has_new=True, new_prior_mean=0.0,
                       new_prior_var=PRIOR_VAR_R):
        k = len(self.codes)
        n = k + (1 if has_new else 0)
        if len(coeffs) != n:
            raise ValueError("observation row dimension mismatch")
        x = np.array([c["mean"] for c in self.codes] + ([new_prior_mean] if has_new else []),
                     dtype=np.float64)
        P = np.zeros((n, n), dtype=np.float64)
        if k:
            P[:k, :k] = self.P
        if has_new:
            P[k, k] = new_prior_var
        P += 1.0 * np.eye(n)
        A = np.asarray(coeffs, dtype=np.float64)
        S = float(A @ P @ A.T + R_OBS)
        if not np.isfinite(S) or S <= 0:
            raise FloatingPointError("nonfinite Kalman innovation variance")
        gain = (P @ A.T) / S
        innovation = float(y - A @ x)
        x = x + gain * innovation
        J = np.eye(n) - np.outer(gain, A)
        P = J @ P @ J.T + R_OBS * np.outer(gain, gain)
        P = 0.5 * (P + P.T)
        smallest = float(np.linalg.eigvalsh(P).min()) if n else 0.0
        if smallest < 0:
            P += (-smallest + KALMAN_JITTER) * np.eye(n)
            smallest = float(np.linalg.eigvalsh(P).min())
        for i, code in enumerate(self.codes):
            code["mean"] = float(x[i])
            code["var"] = float(max(P[i, i], KALMAN_JITTER))
        self.P = P[:k, :k].copy()
        padded = np.zeros(K + 1, dtype=np.float64)
        padded[:n] = A
        self.measurement_rows.append(padded)
        return dict(innovation=innovation, S=S, min_eig=smallest,
                    posterior_trace=float(np.trace(P)),
                    new_mean=float(x[k]) if has_new else None,
                    new_var=float(max(P[k, k], KALMAN_JITTER)) if has_new else None,
                    full_P=P)

    # ---------------- insertion / eviction ----------------
    def insert(self, seed, feature, mean, var, full_P, round_number,
               local_step, reason="new_direction"):
        k = len(self.codes)
        record = None
        if k >= K:
            evict = self._eviction_index()
            old = self.codes[evict]
            record = dict(
                client_id=self.client_id, round=int(round_number),
                local_step=int(local_step), evicted_seed=int(old["seed"]),
                inserted_seed=int(seed), eviction_reason=str(old["evict_reason"]),
                posterior_before=[float(c["mean"]) for c in self.codes],
                posterior_after=[],
            )
        else:
            evict = None
        if evict is None:
            keep = list(range(k))
        else:
            keep = [i for i in range(k) if i != evict]
        P = np.asarray(full_P, dtype=np.float64)
        if P.shape[0] != k + 1:
            raise ValueError("full covariance must include the new direction")
        order = keep + [k]          # index k is the augmented r_new row/column
        new_P = P[np.ix_(order, order)]
        new_codes = [dict(self.codes[i]) for i in keep]
        new_codes.append(dict(seed=int(seed),
                              feature=np.asarray(feature, dtype=np.float64),
                              mean=float(mean), var=float(var), age=0,
                              audits=0, last_step=int(local_step)))
        self.codes = new_codes
        self.P = new_P
        if record is not None:
            record["posterior_after"] = [float(c["mean"]) for c in self.codes]
            self.evictions += 1
        return record, self.P

    def _eviction_index(self):
        features = np.asarray([c["feature"] for c in self.codes])
        gram = np.clip(features @ features.T, -1.0, 1.0)
        np.fill_diagonal(gram, -1.0)
        redundancy = gram.max(axis=1)
        reliability = 1.0 / (1.0 + np.sqrt(np.clip(
            [c["var"] for c in self.codes], 1e-12, None)) / np.sqrt(PRIOR_VAR_H))
        scores = (reliability - EVICT_REDUNDANCY * redundancy
                  - EVICT_AGE * np.asarray([c["age"] for c in self.codes]) / (1 + max(c["age"] for c in self.codes))
                  - EVICT_UNCERTAINTY * np.sqrt(np.clip(
                      [c["var"] for c in self.codes], 0, None)) / np.sqrt(PRIOR_VAR_H)
                  - EVICT_RECENCY * np.asarray([c["last_step"] for c in self.codes]) / 10.0)
        index = int(np.argmin(scores))
        self.codes[index]["evict_reason"] = (
            f"lowest_composite(reliability={reliability[index]:.4f},"
            f"redundancy={redundancy[index]:.4f},age={self.codes[index]['age']})")
        return index

    # ---------------- audit ----------------
    def should_audit(self):
        k = len(self.codes)
        if k < AUDIT_MIN_CODES:
            return False, "too_few_codes"
        if self.total_steps < AUDIT_BOOTSTRAP_STEPS and self.total_steps % AUDIT_BOOTSTRAP_EVERY == 0:
            return True, "bootstrap"
        if self.total_steps % AUDIT_PERIOD != 0:
            return False, "period"
        trace = float(np.trace(self.P)) / max(k, 1)
        if trace > AUDIT_TRACE_RATIO * PRIOR_VAR_H:
            return True, "posterior_trace"
        rank = effective_rank(list(self.measurement_rows))
        if rank and rank < k - AUDIT_RANK_GAP:
            return True, "measurement_rank"
        if self.recent_errors:
            mean_error = float(np.mean(np.abs(list(self.recent_errors))))
            if mean_error > AUDIT_ERROR_RATIO * max(1.0, self.error_scale):
                return True, "prediction_error"
        return False, "none"

    def history_features(self):
        if not self.codes:
            return np.zeros((0, FEATURE_DIM), dtype=np.float64)
        return np.asarray([c["feature"] for c in self.codes], dtype=np.float64)

    # ---------------- persistence ----------------
    def state_dict(self):
        return dict(
            client_id=self.client_id,
            seeds=np.asarray([c["seed"] for c in self.codes], dtype=np.int64),
            features=np.asarray([c["feature"] for c in self.codes], dtype=np.float64).reshape(-1, FEATURE_DIM),
            means=np.asarray([c["mean"] for c in self.codes], dtype=np.float64),
            variances=np.asarray([c["var"] for c in self.codes], dtype=np.float64),
            ages=np.asarray([c["age"] for c in self.codes], dtype=np.float64),
            audits=np.asarray([c["audits"] for c in self.codes], dtype=np.float64),
            last_steps=np.asarray([c["last_step"] for c in self.codes], dtype=np.float64),
            P=self.P.copy(), rls_A=self.rls_A.copy(), rls_b=self.rls_b.copy(),
            rls_samples=np.asarray(self.rls_samples, dtype=np.int64),
            rls_sigma2=np.asarray(self.rls_sigma2, dtype=np.float64),
            error_scale=np.asarray(self.error_scale, dtype=np.float64),
            recent_errors=np.asarray(self.recent_errors, dtype=np.float64),
            measurement_rows=np.asarray(self.measurement_rows, dtype=np.float64).reshape(-1, K + 1)
            if self.measurement_rows else np.zeros((0, K + 1), dtype=np.float64),
            last_round=np.asarray(self.last_round, dtype=np.int64),
            total_steps=np.asarray(self.total_steps, dtype=np.int64),
            evictions=np.asarray(self.evictions, dtype=np.int64),
            audits_total=np.asarray(self.audits, dtype=np.int64),
            cache_values=self.cache_values.copy(),
            cache_valid=np.asarray(int(self.cache_valid), dtype=np.int64),
            cache_last_round=np.asarray(self.cache_last_round, dtype=np.int64),
        )

    @classmethod
    def from_state_dict(cls, data):
        state = cls(int(data["client_id"]))
        seeds = data["seeds"]
        features = data["features"]
        means, variances = data["means"], data["variances"]
        ages, audits = data["ages"], data["audits"]
        last_steps = data["last_steps"]
        for i in range(len(seeds)):
            state.codes.append(dict(
                seed=int(seeds[i]), feature=np.asarray(features[i], dtype=np.float64),
                mean=float(means[i]), var=float(variances[i]), age=float(ages[i]),
                audits=int(audits[i]), last_step=int(last_steps[i])))
        state.P = np.asarray(data["P"], dtype=np.float64).reshape(len(seeds), len(seeds)) if len(seeds) else np.zeros((0, 0))
        state.rls_A = np.asarray(data["rls_A"], dtype=np.float64)
        state.rls_b = np.asarray(data["rls_b"], dtype=np.float64)
        state.rls_samples = int(data["rls_samples"])
        state.rls_sigma2 = float(data["rls_sigma2"])
        state.error_scale = float(data["error_scale"])
        state.recent_errors = deque(np.asarray(data["recent_errors"], dtype=np.float64).tolist(), maxlen=32)
        rows = np.asarray(data["measurement_rows"], dtype=np.float64).reshape(-1, K + 1)
        state.measurement_rows = deque([row for row in rows], maxlen=32)
        state.last_round = int(data["last_round"])
        state.total_steps = int(data["total_steps"])
        state.evictions = int(data["evictions"])
        state.audits = int(data["audits_total"])
        if "cache_values" in data:
            state.cache_values = np.asarray(data["cache_values"], dtype=np.float64)
            state.cache_valid = bool(int(data["cache_valid"]))
            state.cache_last_round = int(data["cache_last_round"])
        return state


def n_order(matrix):
    return int(np.asarray(matrix).shape[0])
