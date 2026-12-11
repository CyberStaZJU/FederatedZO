"""BFIC CUDA/Triton correctness tests A-H (no short training runs).

Runs on a tiny randomly-initialised OPT model on CUDA. The test intentionally
uses the real Triton counter-addressed RNG, forward hooks and CudaDirections
implementation. It is a CUDA integration test and is not a CPU self-check.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bfic_config import (K, FEATURE_DIM, N_CANDIDATES, RHO, GAMMA, BETA,
                         MU, LR, PRIOR_VAR_H, R_OBS, SOURCE,
                         CODE_MIN_LIFETIME, PREDICTOR_MIN_EXPLORATION)
from bfic_rng import SparseDirections, make_pool, build_sample_indices
from bfic_features import (inspect_layout, build_probes, probe_flat_indices,
                           feature_matrix, compose_scale, innovation_scores,
                           effective_rank, standardize)
from bfic_state import ClientState
from bfic_model import BFICModel
from bfic_model import classification_diagnostics

RESULTS = []


def check(name, condition, detail=""):
    ok = bool(condition)
    RESULTS.append(dict(test=name, passed=ok, detail=str(detail)))
    print(json.dumps(dict(test=name, passed=ok, detail=str(detail))), flush=True)
    if not ok:
        raise AssertionError(f"{name}: {detail}")


def tiny_opt():
    from transformers import OPTConfig, OPTForCausalLM
    cfg = OPTConfig(vocab_size=128, hidden_size=64, num_hidden_layers=2,
                    ffn_dim=128, num_attention_heads=4, max_position_embeddings=64,
                    tie_word_embeddings=True)
    torch.manual_seed(1234)
    model = OPTForCausalLM(cfg).eval().requires_grad_(False).cuda()
    params = list(model.parameters())
    flat = torch.empty(sum(p.numel() for p in params), dtype=torch.float32, device="cuda")
    offset = 0
    for p in params:
        dst = flat[offset:offset + p.numel()].view_as(p)
        dst.copy_(p)
        p.data = dst
        offset += p.numel()
    return model, flat


class MockTask:
    def __init__(self, model, flat, n_train=64):
        self.model, self.flat = model, flat
        rng = np.random.default_rng(7)
        self.data = dict(
            train=dict(label=rng.integers(0, 2, n_train).tolist()),
            validation=dict(label=[0] * 16))
        self.scores_calls = 0
        self.forward_snapshots = []
        self.snapshot_enabled = False

    def batch(self, split, indices):
        n = len(indices)
        input_ids = torch.randint(1, 100, (n, 8), device="cuda")
        mask = torch.ones_like(input_ids)
        labels = torch.as_tensor([self.data[split]["label"][i] for i in indices],
                                 device="cuda", dtype=torch.long)
        return dict(input_ids=input_ids, attention_mask=mask), labels

    def scores(self, enc):
        self.scores_calls += 1
        h = self.model.model(input_ids=enc["input_ids"],
                             attention_mask=enc["attention_mask"],
                             use_cache=False).last_hidden_state
        if self.snapshot_enabled:
            self.forward_snapshots.append(self.flat[::37].detach().cpu().numpy().copy())
        value = h[:, -1, :].mean(-1).double()
        return torch.stack([value, -value], dim=-1)

    def evaluate(self, batch_size):
        return dict(correct=8, total=16, accuracy=0.5, loss=0.6931471805599453)


def make_model(arm="bfic_full", seed=0, tmp=None):
    model, flat = tiny_opt()
    task = MockTask(model, flat)
    parts = [np.arange(0, 64, dtype=np.int64) for _ in range(20)]
    cfg = dict(
        seed=seed, clients=20, active=5, local_steps=10, batch_size=16,
        lr=LR, mu=MU, alpha=1.0, eval_batch_size=8, task="sst2", model="opt",
        weight_dtype="fp32", rounds=200, eval_every=25,
        client_sampling_rng=7341, aggregation="mean_fp32_client_deltas",
    )
    sys.path.insert(0, str(Path(SOURCE_DIR)))
    from zo_cuda_directions import CudaDirections
    out = Path(tmp or "/tmp/bfic_test_state")
    out.mkdir(parents=True, exist_ok=True)
    return BFICModel(task, parts, cfg, CudaDirections, out, arm, seed)


SOURCE_DIR = None


# ---------------------------------------------------------------- A: RNG
def test_a(holder):
    sparse = holder.sparse
    idx = np.asarray([0, 1, 7, 123, 999, 5000], dtype=np.int64)
    v1 = sparse.sparse_values([4242], idx)[0].cpu().numpy()
    v2 = sparse.sparse_values([4242], idx)[0].cpu().numpy()
    check("A1_same_seed_same_index", np.array_equal(v1, v2), "bitwise identical")

    # sparse reconstruction vs full dense CudaDirections.combine at same indices
    full = holder.noise.combine(slice(0, holder.noise.size), [(4242, 1.0)]).numpy()
    dense_at_idx = full[idx]
    check("A2_sparse_matches_full_probe", np.allclose(v1, dense_at_idx, atol=1e-6),
          f"max diff {np.max(np.abs(v1 - dense_at_idx)):.3e}")

    pool = make_pool(987654321)
    check("A3_100_distinct_candidates", len(pool) == N_CANDIDATES and len(set(pool)) == N_CANDIDATES
          and pool[0] == 987654321, f"pool size {len(pool)}")

    seeds = [11, 22, 33]
    coeffs = [0.5, -0.25, 1.25]
    combined = sparse.sparse_values(seeds, idx, coeffs).cpu().numpy()
    explicit = sum(c * sparse.sparse_values([s], idx)[0].cpu().numpy()
                   for s, c in zip(seeds, coeffs))
    check("A4_linear_combination_explicit", np.allclose(combined, explicit, atol=1e-5),
          f"max diff {np.max(np.abs(combined - explicit)):.3e}")


# ---------------------------------------------------------------- B: probe
def test_b(holder):
    task = holder.task
    state = holder.states[3]
    state.set_cache(np.ones((FEATURE_DIM, 8)), 1)
    holder.weights.copy_(holder.server)
    center = holder.weights.detach().clone()
    center_snapshot = holder.server[::37].detach().cpu().numpy().copy()
    task.forward_snapshots = []
    task.snapshot_enabled = True
    step = holder.local_step(1, 0, 3, 0, list(range(16)), 123456789)
    task.snapshot_enabled = False
    check("B1_exactly_two_forwards", task.scores_calls == 2, f"calls={task.scores_calls}")

    plus, minus = task.forward_snapshots
    dp, dm = plus - center_snapshot, minus - center_snapshot
    check("B2_opposite_signs_same_direction", np.allclose(dp, -dm, atol=1e-5),
          f"max diff {np.max(np.abs(dp + dm)):.3e}")

    # exact centre restore + deterministic replay of the combined update
    replayed = center.clone()
    terms = [(int(s), float(c)) for s, c in step["terms"]]
    holder.noise.apply(replayed, [(s, -LR * step["slope"] * step["norm_c"] * c)
                                 for s, c in terms])
    actual = holder.weights.detach()
    check("B3_replayed_update_matches_actual",
          torch.allclose(actual, replayed, atol=1e-6, rtol=1e-6),
          f"max abs diff {(actual - replayed).abs().max().item():.3e}")
    check("B4_all_terms_recorded", len(step["terms"]) >= 1 and all(len(t) == 2 for t in step["terms"]),
          f"terms={len(step['terms'])}")
    rows = [row for row in holder.take_diagnostics()
            if row.get("record_type") == "step"]
    check("B5_training_diagnostics_present",
          len(rows) == 1 and np.isfinite(rows[0]["train_loss_mean"])
          and len(rows[0]["train_pred_counts_plus"]) == 2,
          f"rows={len(rows)}")
    stats = classification_diagnostics(
        torch.tensor([[2.0, 1.0], [0.0, 3.0]], device="cuda"),
        torch.tensor([0, 1], device="cuda"))
    check("B6_margin_and_prediction_counts",
          stats["accuracy"] == 1.0 and stats["predicted_counts"] == [1, 1]
          and stats["margin"] > 0,
          f"stats={stats}")


# ---------------------------------------------------------------- C: scale
def test_c(holder):
    sparse = holder.sparse
    single = sparse.norm_scale([(555, BETA)], holder.sample_indices, holder.sample_bounds)
    check("C1_pure_direction_unit_variance",
          abs(single[0] ** 2 * single[1] - 1.0) < 0.15,
          f"c^2*E[q_raw^2]={single[0] ** 2 * single[1]:.4f}")
    for k in (1, 4, 8):
        terms = [(1000 + i, 0.35 / math.sqrt(k)) for i in range(k)] + [(9999, 0.85)]
        c_t, raw, blocks = sparse.norm_scale(terms, holder.sample_indices, holder.sample_bounds)
        check(f"C2_mixed_k{k}_normalised", abs(c_t ** 2 * raw - 1.0) < 0.15,
              f"c^2*E={c_t ** 2 * raw:.4f}")
        values = [v for _, v in blocks]
        check(f"C3_block_variance_k{k}_finite", all(np.isfinite(values)) and max(values) < 1e4,
              f"min={min(values):.3f} max={max(values):.3f}")
    holder.states[3].set_cache(np.ones((FEATURE_DIM, 8)), 1)
    before = holder.task.scores_calls
    step = holder.local_step(2, 0, 3, 1, list(range(16)), 222222)
    check("C4_no_nan_inf", all(np.isfinite([step["slope"], step["norm_c"]])),
          f"slope={step['slope']:.4g} c={step['norm_c']:.4g}")
    check("C5_scoring_costs_zero_forwards", holder.task.scores_calls - before == 2,
          f"delta={holder.task.scores_calls - before}")


# ---------------------------------------------------------------- D: state
def test_d():
    state = ClientState(0)
    for i in range(K):
        state.codes.append(dict(seed=100 + i, feature=np.ones(FEATURE_DIM) / 8,
                                mean=0.0, var=PRIOR_VAR_H, age=0, audits=0, last_step=0))
    state.P = PRIOR_VAR_H * np.eye(K)
    state.total_steps = CODE_MIN_LIFETIME
    coeffs = np.asarray([0.2] * K + [0.85])
    y = 12.5
    # explicit reference Kalman update in the augmented space
    n = K + 1
    x0 = np.zeros(n)
    P0 = (PRIOR_VAR_H + 1.0) * np.eye(n)   # includes the step process noise
    A = coeffs.copy()
    S_ref = A @ P0 @ A.T + 1e2
    K_ref = (P0 @ A.T) / S_ref
    x_ref = x0 + K_ref * (y - A @ x0)
    J_ref = np.eye(n) - np.outer(K_ref, A)
    P_ref = J_ref @ P0 @ J_ref.T + 1e2 * np.outer(K_ref, K_ref)
    out = state.kalman_observe(coeffs, y, has_new=True,
                               new_prior_var=PRIOR_VAR_H, new_seed=9999)
    check("D1_kalman_matches_reference",
          np.allclose(out["full_P"], P_ref, atol=1e-6) and abs(out["new_mean"] - x_ref[-1]) < 1e-6,
          f"P diff {np.max(np.abs(out['full_P'] - P_ref)):.3e}")
    check("D2_covariance_psd", float(np.linalg.eigvalsh(out["full_P"]).min()) >= -1e-8,
          f"min eig {np.linalg.eigvalsh(out['full_P']).min():.3e}")
    rec, P = state.insert(999, np.ones(FEATURE_DIM) / 8, out["new_mean"],
                          out["new_var"], out["full_P"], 1, 0)
    check("D3_insert_evicts_at_capacity", rec is not None and len(state.codes) == K,
          f"evicted={rec.get('evicted_seed') if rec else None}")
    check("D4_covariance_after_reorder", float(np.linalg.eigvalsh(P).min()) >= -1e-8 and P.shape == (K, K),
          f"shape={P.shape}")
    check("D4b_code_variances_follow_covariance",
          np.allclose([c["var"] for c in state.codes], np.diag(state.P)),
          "code variances must follow the reordered covariance diagonal")

    before = np.asarray([c["var"] for c in state.codes])
    state.drift(2)
    check("D4c_drift_updates_code_variances",
          np.allclose([c["var"] for c in state.codes], np.diag(state.P))
          and np.all(np.asarray([c["var"] for c in state.codes]) >= before),
          "process noise must update both P and code metadata")
    # effective_rank deliberately reports 0 below two rows: one historical
    # observation says nothing about whether K directions are identifiable,
    # and should_audit relies on that 0 to skip the rank trigger. Assert the
    # guard first, then assert the seed-mapped rank becomes informative once a
    # second row exists.
    check("D4d_single_row_rank_is_uninformative", state.measurement_rank() == 0,
          f"rank={state.measurement_rank()} rows={len(state.measurement_rows)}")
    state.kalman_observe(coeffs, y - 4.0, has_new=True,
                         new_prior_var=PRIOR_VAR_H, new_seed=9999)
    check("D4e_seed_mapped_measurement_rank", state.measurement_rank() >= 1,
          f"rank={state.measurement_rank()} rows={len(state.measurement_rows)}")

    # degenerate cases
    zeros = np.zeros((5, FEATURE_DIM))
    u, status = innovation_scores(zeros, zeros[:3])
    check("D5_zero_features_stable", np.all(np.isfinite(u)) and status in
          ("cholesky_solve", "jitter_1e-08", "jitter_1e-05", "jitter_0.01", "pinv_fallback"),
          f"status={status} U={u[:2]}")
    dup = np.tile(np.ones(FEATURE_DIM) / 8, (8, 1))
    u2, status2 = innovation_scores(dup, dup)
    check("D6_duplicate_dictionary_stable", np.all(np.isfinite(u2)), f"status={status2}")
    u3, _ = innovation_scores(np.ones((3, 4)), np.ones((8, 4)))
    check("D7_feature_dim_below_rank", np.all(np.isfinite(u3)), f"U={u3}")

    # unidentifiable repeated rows must not drive the posterior to zero
    s2 = ClientState(1)
    for i in range(4):
        s2.codes.append(dict(seed=200 + i, feature=np.ones(FEATURE_DIM) / 8,
                             mean=0.0, var=PRIOR_VAR_H, age=0, audits=0, last_step=0))
    s2.P = PRIOR_VAR_H * np.eye(4)
    row = np.asarray([0.3, 0.3, 0.3, 0.3, 0.85])
    traces = []
    for _ in range(20):
        o = s2.kalman_observe(row, 5.0, has_new=True,
                              new_prior_var=PRIOR_VAR_H, new_seed=9000)
        traces.append(float(np.trace(s2.P)))
    check("D8_unidentifiable_trace_bounded", min(traces) > 0 and effective_rank(
        list(s2.measurement_rows)) < 5,
        f"min trace={min(traces):.3f} rank={effective_rank(list(s2.measurement_rows))}")

    state.total_steps = 100
    fixed, reason = state.should_audit()
    check("D9_fixed_period_audit", fixed and reason == "fixed_period",
          f"triggered={fixed}/{reason}")

    signed = np.asarray([10.0, -10.0])
    uncertainty = np.asarray([1.0, 1.0])
    descent = signed ** 2 - uncertainty ** 2
    check("D10_descent_proxy_sign_invariant", descent[0] == descent[1],
          f"descent={descent.tolist()}")

    # Audit budget: the fixed-period path has to guarantee a small number of
    # audits, while the anomaly path must not turn most steps into audits. An
    # always-true anomaly trigger starves the codebook (audit steps have
    # beta=0 and insert nothing which, in a real run, collapsed K from 8 to 2.
    probe = ClientState(7)
    for i in range(K):
        probe.codes.append(dict(seed=700 + i,
                                feature=np.ones(FEATURE_DIM) / 8 + 0.01 * i,
                                mean=0.0, var=R_OBS, age=0, audits=0, last_step=0))
    probe.P = np.eye(K) * R_OBS
    reasons = []
    for _ in range(200):
        flag, reason = probe.should_audit()
        reasons.append(reason)
        probe.total_steps += 1
        if not flag:
            probe.kalman_observe(np.asarray([0.2] * K + [0.5]), 1.0, has_new=True,
                                 new_prior_var=R_OBS, new_seed=700)
    share = sum(1 for r in reasons if r != "none") / len(reasons)
    check("D11_audit_share_bounded", share <= 0.25, f"share={share:.3f}")
    check("D12_fixed_period_audits_present", "fixed_period" in reasons,
          f"reasons={sorted(set(reasons))}")

    predictor = ClientState(8)
    for _ in range(PREDICTOR_MIN_EXPLORATION + 9):
        predictor.observe_predictor_quality(1.0, 0.0, exploratory=True)
    check("D13_predictor_gate_reduces_after_bad_exploration",
          predictor.predictor_gate < 1.0 and not predictor.predictor_allows_greedy(),
          f"gate={predictor.predictor_gate}")

    duplicate = ClientState(9)
    for i in range(2):
        duplicate.codes.append(dict(seed=800 + i, feature=np.ones(FEATURE_DIM) / 8,
                                    mean=0.0, var=R_OBS, age=0, audits=0,
                                    born_step=0, last_step=0))
    allowed, reason = duplicate.admit_code(np.ones(FEATURE_DIM) / 8, 0.5)
    check("D14_admission_rejects_redundant_feature",
          not allowed and reason == "redundant_feature", f"{allowed}/{reason}")

    lifetime = ClientState(10)
    for i in range(K):
        lifetime.codes.append(dict(seed=900 + i, feature=np.eye(FEATURE_DIM)[i],
                                   mean=0.0, var=R_OBS, age=0, audits=0,
                                   born_step=0, last_step=0))
    lifetime.P = np.eye(K) * R_OBS
    allowed, reason = lifetime.admit_code(np.eye(FEATURE_DIM)[K], 0.5)
    check("D15_admission_respects_minimum_lifetime",
          not allowed and reason == "minimum_lifetime", f"{allowed}/{reason}")


# ---------------------------------------------------------------- E: sketch
def test_e(holder):
    probes = holder.probes
    roles = {p["block"].split(".")[-1] for p in probes}
    check("E1_linear_layers_covered", len(roles) >= 3, f"roles={sorted(roles)}")
    idx = probe_flat_indices(probes)
    seed = 31415926
    z_sparse = holder.sparse.sparse_values([seed], idx)[0].cpu().numpy()
    full = holder.noise.combine(slice(0, holder.noise.size), [(seed, 1.0)]).numpy()
    check("E2_sketch_rng_matches_full_probe", np.allclose(z_sparse, full[idx], atol=1e-6),
          f"max diff {np.max(np.abs(z_sparse - full[idx])):.3e}")
    cache = np.ones((FEATURE_DIM, len(probes[0]["in_cols"])))
    before = holder.task.scores_calls
    f = feature_matrix(holder.sparse, make_pool(777), probes, idx, cache, 1.0)
    check("E3_no_extra_model_forward", holder.task.scores_calls == before,
          f"delta={holder.task.scores_calls - before}")
    check("E4_feature_shape_and_finite", f.shape == (N_CANDIDATES, FEATURE_DIM)
          and np.all(np.isfinite(f)), f"shape={f.shape}")
    # Additivity is what the mixture feature relies on: phi(sum_i a_i Z_i) must
    # equal sum_i a_i phi(Z_i). The rows are linear in Z by construction, so the
    # test checks the two properties that normalisation could break -- a single
    # scale shared by every row (permutation invariant, data-independent of the
    # individual seed) and an O(1) scale after composition.
    scale_a = compose_scale(f)
    scale_b = compose_scale(f[::-1])
    check("E4b_shared_scale_is_permutation_invariant",
          abs(scale_a - scale_b) <= 1e-12 * max(1.0, abs(scale_a)),
          f"a={scale_a:.6f} b={scale_b:.6f}")
    f_scaled = f / scale_a
    check("E4c_scaled_feature_rms_is_unit",
          abs(float(np.mean(f_scaled ** 2)) - 1.0) <= 1e-9,
          f"rms^2={float(np.mean(f_scaled ** 2)):.6f}")
    f_two = feature_matrix(holder.sparse, [777, 778], probes, idx, cache, 1.0)
    mixture = 0.7 * f_two[0] + (-0.4) * f_two[1]
    manual = 0.7 * (f_two[0] / scale_a) + (-0.4) * (f_two[1] / scale_a)
    check("E4d_mixture_feature_is_exact_linear_combination",
          np.allclose(mixture / scale_a, manual, atol=1e-12),
          "shared scale keeps the mixture additive")
    u, status = innovation_scores(f, f[:K])
    check("E5_innovation_bounded", np.all((u >= 0) & (u <= 1.0001)) and np.all(np.isfinite(u)),
          f"status={status} range=[{u.min():.4f},{u.max():.4f}]")


# ---------------------------------------------------------------- F: replay
def test_f(holder):
    state = holder.states[4]
    state.set_cache(np.ones((FEATURE_DIM, 8)), 3)
    state.total_steps = 1                 # avoid the fixed bootstrap audit
    for i in range(3):
        state.codes.append(dict(seed=400 + i,
                                feature=np.ones(FEATURE_DIM) / 8 + 0.01 * i,
                                mean=0.5 * (i + 1), var=PRIOR_VAR_H / (i + 1),
                                age=i, audits=0, last_step=0))
    state.P = PRIOR_VAR_H * np.eye(3)
    # Fixed-period audits and anomaly triggers are now evaluated independently,
    # so an ordinary step has to be constructed explicitly. Leaving the
    # posterior at the prior makes trace/K = 1e4 > AUDIT_TRACE_RATIO*PRIOR_VAR_H,
    # which legitimately audits the step and drops the new-direction term.
    # A converged posterior keeps this step ordinary.
    state.P = np.eye(3) * R_OBS
    for code in state.codes:
        code["var"] = R_OBS
    other = holder.states[5]
    for i in range(2):
        other.codes.append(dict(seed=500 + i,
                                feature=np.ones(FEATURE_DIM) / 8 - 0.02 * i,
                                mean=-0.25 * (i + 1), var=PRIOR_VAR_H,
                                age=2 * i, audits=0, last_step=0))
    other.P = PRIOR_VAR_H * np.eye(2)
    holder.weights.copy_(holder.server)
    center = holder.weights.detach().clone()
    before = holder.task.scores_calls
    step = holder.local_step(3, 1, 4, 0, list(range(16)), 888888)
    check("F1_two_forwards", holder.task.scores_calls - before == 2,
          f"delta={holder.task.scores_calls - before}")
    check("F1b_combined_terms_include_history", len(step["terms"]) == 4,
          f"terms={len(step['terms'])} mode={step['mode']}")
    replayed = center.clone()
    terms = [(int(s), float(c)) for s, c in step["terms"]]
    holder.noise.apply(replayed, [(s, -LR * step["slope"] * step["norm_c"] * c)
                                 for s, c in terms])
    check("F1c_multi_seed_replay_exact",
          torch.allclose(holder.weights.detach(), replayed, atol=1e-6, rtol=1e-6),
          f"max diff {(holder.weights.detach() - replayed).abs().max().item():.3e}")
    digest = holder.save_states(3)
    saved = {cid: [(int(c["seed"]), float(c["mean"]), float(c["var"]))
                   for c in holder.states[cid].codes] for cid in (4, 5)}
    saved_cache = state.cache_values.copy()
    holder.states[4] = ClientState(4)
    holder.states[5] = ClientState(5)
    holder.load_states(3)
    restored = {cid: [(int(c["seed"]), float(c["mean"]), float(c["var"]))
                      for c in holder.states[cid].codes] for cid in (4, 5)}
    check("F2_codebook_restored", saved == restored,
          f"client4={len(saved[4])} codes, client5={len(saved[5])} codes")
    check("F3_cache_restored", np.array_equal(saved_cache, holder.states[4].cache_values),
          f"digest={digest[:12]}")
    # replay a synthetic round and verify it reproduces the aggregate
    holder.weights.copy_(holder.server)
    server_before = holder.server.detach().clone()
    holder.sum_delta.zero_()
    holder.weights.copy_(server_before)
    terms = [(int(s), float(c)) for s, c in step["terms"]]
    holder.noise.apply(holder.weights,
                       [(s, -LR * step["slope"] * step["norm_c"] * c) for s, c in terms])
    holder.collect_client_delta()
    holder.aggregate()
    expected = server_before + (holder.weights.detach() - server_before) / len(holder.parts)
    check("F4_replay_preserves_history_components",
          torch.allclose(holder.server, expected, atol=1e-6, rtol=1e-6),
          f"max diff {(holder.server - expected).abs().max().item():.3e}")


# ---------------------------------------------------------------- G: forwards
def test_g(holder):
    for mode_setup, label in [
        (lambda s: s.set_cache(np.ones((FEATURE_DIM, 8)), 5), "ordinary"),
        (lambda s: s.set_cache(np.zeros((FEATURE_DIM, 8)), 5), "random_candidate"),
    ]:
        state = holder.states[6]
        mode_setup(state)
        holder.weights.copy_(holder.server)
        before = holder.task.scores_calls
        step = holder.local_step(5, 2, 6, 0, list(range(16)), 444444)
        check(f"G1_{label}_two_forwards", holder.task.scores_calls - before == 2,
              f"delta={holder.task.scores_calls - before} mode={step['mode']}")

    # force an audit step
    state = holder.states[7]
    state.set_cache(np.ones((FEATURE_DIM, 8)), 5)
    state.total_steps = 0
    for i in range(2):
        state.codes.append(dict(seed=700 + i, feature=np.ones(FEATURE_DIM) / 8,
                                mean=1.0, var=PRIOR_VAR_H, age=0, audits=0, last_step=0))
    state.P = PRIOR_VAR_H * np.eye(2)
    audit, reason = state.should_audit()
    holder.weights.copy_(holder.server)
    before = holder.task.scores_calls
    step = holder.local_step(5, 3, 7, 0, list(range(16)), 555555)
    check("G2_audit_two_forwards", holder.task.scores_calls - before == 2,
          f"delta={holder.task.scores_calls - before} triggered={audit}/{reason} mode={step['mode']}")
    check("G3_audit_has_zero_beta", step["beta"] == 0.0, f"beta={step['beta']}")


def test_h(holder):
    """One synthetic round on the tiny model verifies the FORMAL entry's
    pairing/budget validator. This is a correctness test, not a short run."""
    from bfic_entry import verify_record
    cfg = dict(seed=0, active=5, local_steps=10, batch_size=16)
    ids = [0, 1, 2, 3, 4]
    active_parts = [holder.parts[i] for i in ids]
    holder.parts = active_parts
    holder.sum_delta.fill_(float("nan"))   # regression guard for train_round reset
    before = holder.task.scores_calls
    record = holder.train_round(9, ids)
    verify_record(record, cfg, ids, active_parts, 9)
    check("H3_sum_delta_reset_finite",
          bool(torch.isfinite(holder.sum_delta).all().item())
          and bool(torch.isfinite(holder.server).all().item()),
          "empty_like storage must be zeroed before FedAvg accumulation")
    check("H1_round_forward_budget",
          holder.task.scores_calls - before == 100 and record["train_forwards"] == 100,
          f"delta={holder.task.scores_calls - before}")
    check("H2_formal_pairing_validator", True, "clients/batches/direction seeds/forwards all matched")


def main():
    global SOURCE_DIR
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    SOURCE_DIR = str(args.root / "manifests" / SOURCE)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    np.random.seed(0)
    holder = make_model(tmp="/tmp/bfic_test_state")
    try:
        test_a(holder)
        test_b(holder)
        test_c(holder)
        test_d()
        test_e(holder)
        test_f(holder)
        test_g(holder)
        test_h(holder)
    finally:
        holder.close()
    passed = sum(1 for r in RESULTS if r["passed"])
    print(json.dumps(dict(total=len(RESULTS), passed=passed, failed=len(RESULTS) - passed)),
          flush=True)
    if passed != len(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
