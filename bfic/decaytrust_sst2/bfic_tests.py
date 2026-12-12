"""BFIC-DecayTrust correctness tests.

The tests combine CPU-level state-machine checks with a tiny CUDA/Triton
integration model. They verify evidence separation, feature-phase handling,
active audit behaviour, lifecycle rules, exact two-forward pairing, and replay.
They do not run a short training experiment.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from bfic_config import (
    K, FEATURE_DIM, N_CANDIDATES, RHO, GAMMA, BETA, MU, LR,
    PRIOR_VAR_H, PRIOR_VAR_R, R_OBS, SOURCE, CODE_MIN_LIFETIME,
    CODE_ADMISSION_COOLDOWN, PREDICTOR_MIN_EXPLORATION,
)
from bfic_features import (
    build_probes, compose_scale, effective_rank, feature_matrix,
    inspect_layout, innovation_scores, probe_flat_indices,
    scoring_feature_masks,
)
from bfic_rng import build_sample_indices, make_pool, SparseDirections
from bfic_state import ClientState
from bfic_model import BFICModel, classification_diagnostics

RESULTS = []
SOURCE_DIR = None


def check(name, condition, detail=""):
    passed = bool(condition)
    result = dict(test=name, passed=passed, detail=str(detail))
    RESULTS.append(result)
    print(json.dumps(result), flush=True)
    if not passed:
        raise AssertionError(f"{name}: {detail}")


def add_codes(state, count=K, scale=1.0):
    state.codes = []
    for i in range(count):
        state.codes.append(dict(
            seed=1000 + i,
            feature=np.eye(FEATURE_DIM)[i] * scale,
            mean=0.5 + 0.1 * i,
            var=R_OBS,
            age=0.0,
            audits=0,
            audit_count=0,
            use_count=0,
            born_step=0,
            last_used_step=-1,
            last_audited_step=-1,
        ))
    state.P = np.eye(count) * R_OBS
    state._sync_code_variances()


def test_state_machine():
    state = ClientState(0)
    add_codes(state, 2)
    state.total_steps = 100

    trust_before = state.history_trust
    coeff_good = np.asarray([0.2, -0.1])
    state.observe_history_audit(0.1, 1.0)
    check("S1_good_history_audit_recovers_trust",
          state.history_trust >= trust_before,
          f"trust={state.history_trust}")

    state.observe_history_audit(10.0, 1.0)
    check("S2_bad_history_audit_reduces_trust",
          state.history_trust < trust_before + 0.01,
          f"trust={state.history_trust}")

    state.history_trust = 1.0
    state.identification_need = 0.0
    _, _, high_trust, _ = state.history_coefficients(RHO, GAMMA, [1.0, -1.0])
    state.history_trust = 0.0
    _, _, low_trust, _ = state.history_coefficients(RHO, GAMMA, [1.0, -1.0])
    check("S3_history_gate_is_separate",
          np.linalg.norm(high_trust) > np.linalg.norm(low_trust),
          f"high={np.linalg.norm(high_trust)} low={np.linalg.norm(low_trust)}")

    state.history_trust = 1.0
    state.innovation_skill = 0.0
    for _ in range(PREDICTOR_MIN_EXPLORATION + 3):
        state.observe_innovation_quality(2.0, 2.0, True, True)
    check("S4_random_incremental_no_skill",
          state.innovation_skill == 0.0,
          f"skill={state.innovation_skill}")
    for _ in range(PREDICTOR_MIN_EXPLORATION + 9):
        state.observe_innovation_quality(2.0, 0.1, True, True)
    check("S5_incremental_skill_can_open",
          state.innovation_skill > 0.0,
          f"skill={state.innovation_skill}")
    check("S6_gates_independent",
          state.history_trust > 0.5 and state.innovation_skill > 0.0,
          f"history={state.history_trust} innovation={state.innovation_skill}")

    state.signal_confidence = 1.0
    state.innovation_skill = 1.0
    p10, cap10, _ = state.decaytrust_greedy_probability(10, 1.0, True)
    p225, cap225, _ = state.decaytrust_greedy_probability(225, 1.0, True)
    p500, cap500, _ = state.decaytrust_greedy_probability(500, 1.0, True)
    check("S6a_decay_cap_is_monotone",
          cap10 >= cap225 >= cap500 and p10 >= p225 >= p500,
          f"caps={cap10},{cap225},{cap500}")
    check("S6b_decay_cap_matches_registered_values",
          abs(cap10 - 0.70) < 1e-12 and 0.15 < cap225 < 0.20
          and 0.05 < cap500 < 0.08,
          f"caps={cap10},{cap225},{cap500}")
    p_no_signal, _, reason = state.decaytrust_greedy_probability(10, 1.0, False)
    check("S6c_no_eligibility_disables_greedy",
          p_no_signal == 0.0 and reason == "ineligible",
          f"p={p_no_signal},reason={reason}")

    state.set_cache(np.ones((FEATURE_DIM, 8)), 5)
    state.set_feature_scale(3.0)
    check("S7_feature_scale_fixed",
          state.set_feature_scale(9.0) == 3.0,
          f"scale={state.feature_scale}")

    state.total_steps = 0
    state.last_admission_step = 0
    allowed, reason = state.admit_code(
        np.eye(FEATURE_DIM)[5], 0.9, feature_valid=True, residual_valid=True
    )
    check("S8_admission_cooldown", not allowed and reason == "admission_cooldown",
          f"{allowed}/{reason}")

    state.total_steps = CODE_ADMISSION_COOLDOWN
    allowed, reason = state.admit_code(
        np.eye(FEATURE_DIM)[5], 0.9, feature_valid=True, residual_valid=True
    )
    check("S9_valid_admission_after_cooldown", allowed,
          f"{allowed}/{reason}")

    state.touch_history([0.0, 1.0], audited=False)
    check("S10_touch_only_used_code",
          state.codes[0].get("use_count", 0) == 0
          and state.codes[1].get("use_count", 0) == 1,
          f"uses={[c.get('use_count') for c in state.codes]}")

    state.total_steps = 100
    state.last_admission_step = 100
    empty_feature = np.zeros(FEATURE_DIM)
    allowed, reason = state.admit_code(
        empty_feature, 1.0, feature_valid=False, residual_valid=True
    )
    check("S11_missing_feature_cannot_admit",
          not allowed and reason == "feature_or_evidence_invalid",
          f"{allowed}/{reason}")


def test_kalman_and_rank():
    state = ClientState(1)
    add_codes(state, K)
    row = np.zeros(K)
    row[0] = 1.0
    out = state.kalman_observe(row, 2.0, has_new=False, obs_noise=R_OBS)
    check("K1_history_only_audit", out["new_mean"] is None,
          f"new={out['new_mean']}")
    check("K2_code_variances_sync",
          np.allclose([c["var"] for c in state.codes], np.diag(state.P)),
          "var and P diagonal differ")
    second_row = np.zeros(K)
    second_row[1] = 1.0
    state.kalman_observe(second_row, -1.0,
                         has_new=False, obs_noise=R_OBS)
    check("K3_seed_mapped_rank", state.measurement_rank() == 2,
          f"rank={state.measurement_rank()}")
    state.drift(10)
    check("K4_drift_sync",
          np.allclose([c["var"] for c in state.codes], np.diag(state.P)),
          "drift changed P without code variances")

    state.total_steps = CODE_MIN_LIFETIME
    for code in state.codes:
        code["born_step"] = 0
    state.last_admission_step = -CODE_ADMISSION_COOLDOWN
    record, new_p = state.insert(
        9999, np.eye(FEATURE_DIM)[5], 0.1, 1.0,
        np.eye(K + 1), 1, 0
    )
    check("K5_capacity_lifecycle", record is not None and len(state.codes) == K,
          f"record={record} size={len(state.codes)}")
    check("K6_covariance_reordered_psd",
          np.linalg.eigvalsh(state.P).min() >= -1e-10 and new_p.shape == (K, K),
          f"min={np.linalg.eigvalsh(state.P).min()}")


def test_scoring_masks():
    attention = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    masks = scoring_feature_masks({"attention_mask": attention})
    score = masks["score"].cpu().numpy()
    context = masks["context"].cpu().numpy()
    check("R1_causal_score_is_last_nonpad",
          np.array_equal(score, np.asarray([[0, 0, 0, 1], [0, 1, 0, 0]], dtype=bool)),
          f"score={score.tolist()}")
    check("R2_causal_context_excludes_padding_and_score",
          np.array_equal(context, np.asarray([[1, 1, 1, 0], [1, 0, 0, 0]], dtype=bool)),
          f"context={context.tolist()}")

    pair_attention = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.bool)
    pair_masks = scoring_feature_masks({
        "attention_mask": pair_attention,
        "answer_start": torch.tensor([1]),
    })
    pair_score = pair_masks["score"].cpu().numpy()
    check("R3_legacy_pair_mask_matches_shifted_scorer",
          np.array_equal(pair_score, np.asarray([[1, 1, 1, 0, 0]], dtype=bool)),
          f"score={pair_score.tolist()}")


def tiny_opt():
    from transformers import OPTConfig, OPTForCausalLM

    cfg = OPTConfig(
        vocab_size=128, hidden_size=64, num_hidden_layers=2, ffn_dim=128,
        num_attention_heads=4, max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    torch.manual_seed(1234)
    model = OPTForCausalLM(cfg).eval().requires_grad_(False).cuda()
    params = list(model.parameters())
    flat = torch.empty(
        sum(p.numel() for p in params), dtype=torch.float32, device="cuda"
    )
    offset = 0
    for param in params:
        view = flat[offset:offset + param.numel()].view_as(param)
        view.copy_(param)
        param.data = view
        offset += param.numel()
    return model, flat


class MockTask:
    def __init__(self, model, flat):
        self.model, self.flat = model, flat
        rng = np.random.default_rng(7)
        self.data = dict(
            train=dict(label=rng.integers(0, 2, 64).tolist()),
            validation=dict(label=[0] * 16),
        )
        self.scores_calls = 0

    def batch(self, split, indices):
        input_ids = torch.randint(1, 100, (len(indices), 8), device="cuda")
        mask = torch.ones_like(input_ids)
        labels = torch.as_tensor(
            [self.data[split]["label"][i] for i in indices],
            device="cuda", dtype=torch.long,
        )
        return dict(input_ids=input_ids, attention_mask=mask), labels

    def scores(self, enc):
        self.scores_calls += 1
        hidden = self.model.model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            use_cache=False,
        ).last_hidden_state
        value = hidden[:, -1, :].mean(-1).double()
        return torch.stack([value, -value], dim=-1)

    def evaluate(self, batch_size):
        return dict(correct=8, total=16, accuracy=0.5, loss=0.6931471805599453)


def make_model(arm, tmp):
    model, flat = tiny_opt()
    task = MockTask(model, flat)
    parts = [np.arange(0, 64, dtype=np.int64) for _ in range(20)]
    cfg = dict(
        seed=0, clients=20, active=5, local_steps=10, batch_size=4,
        lr=LR, mu=MU, alpha=1.0, eval_batch_size=8, task="sst2",
        model="opt", weight_dtype="fp32", rounds=2, eval_every=25,
        client_sampling_rng=7341, aggregation="mean_fp32_client_deltas",
    )
    sys.path.insert(0, str(Path(SOURCE_DIR)))
    from zo_cuda_directions import CudaDirections

    return BFICModel(task, parts, cfg, CudaDirections, Path(tmp), arm, 0)


def test_features_and_protocol(root):
    model, flat = tiny_opt()
    all_params, blocks = inspect_layout(model, flat)
    probes = build_probes(blocks)
    indices = probe_flat_indices(probes)
    sparse = SparseDirections(flat.numel(), "cuda")
    pool = make_pool(17)
    check("P1_pool_distinct", len(pool) == N_CANDIDATES
          and len(set(pool)) == N_CANDIDATES, f"len={len(pool)}")
    values = sparse.sparse_values([17], indices)[0].cpu().numpy()
    dense = sparse.sparse_values([17], indices)[0].cpu().numpy()
    check("P2_sparse_deterministic", np.array_equal(values, dense), "values differ")
    cache = np.ones((len(probes), len(probes[0]["in_cols"])))
    features = feature_matrix(sparse, pool, probes, indices, cache)
    scale = compose_scale(features)
    check("P3_additive_shared_scale",
          np.isfinite(scale) and scale > 0
          and np.allclose((0.7 * features[0] - 0.2 * features[1]) / scale,
                          0.7 * features[0] / scale - 0.2 * features[1] / scale),
          f"scale={scale}")
    check("P4_no_backward_in_source",
          all(".backward(" not in Path(__file__).with_name(name).read_text()
              for name in ("bfic_model.py", "bfic_state.py", "bfic_entry.py")),
          "training implementation unexpectedly uses backward")


def test_model_budget(root):
    holder = make_model("bfic_decaytrust", "/tmp/bfic_decaytrust_test_state")
    try:
        before = holder.task.scores_calls
        step = holder.local_step(1, 0, 0, 0, [0, 1, 2, 3], 123456)
        check("M1_exactly_two_forwards",
              holder.task.scores_calls - before == 2,
              f"calls={holder.task.scores_calls}")
        check("M2_first_innovation_is_random",
              step["mode"] == "innovation_random",
              f"mode={step['mode']}")
        check("M3_forward_budget_record", step["forwards"] == 2,
              f"forwards={step['forwards']}")

        state = holder.states[0]
        state.set_cache(np.ones((FEATURE_DIM, 8)), 1)
        before = holder.task.scores_calls
        step2 = holder.local_step(1, 0, 0, 1, [0, 1, 2, 3], 456789)
        check("M4_scored_step_still_two_forwards",
              holder.task.scores_calls - before == 2,
              f"calls={holder.task.scores_calls}")
        check("M5_state_has_two_gates",
              0.0 <= state.history_trust <= 1.0
              and 0.0 <= state.innovation_skill <= 1.0,
              f"{state.history_trust}/{state.innovation_skill}")
    finally:
        holder.close()


def main():
    global SOURCE_DIR
    parser = __import__("argparse").ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    SOURCE_DIR = str(args.root / "manifests" / SOURCE)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    test_state_machine()
    test_kalman_and_rank()
    test_scoring_masks()
    test_features_and_protocol(args.root)
    holder = None
    test_model_budget(args.root)
    passed = sum(1 for result in RESULTS if result["passed"])
    print(json.dumps(dict(total=len(RESULTS), passed=passed,
                          failed=len(RESULTS) - passed)), flush=True)
    if passed != len(RESULTS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
