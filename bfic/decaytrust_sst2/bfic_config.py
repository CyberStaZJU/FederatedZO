"""BFIC-DecayTrust SST-2 protocol.

Historical 20c5a500 protocol verbatim: 500 rounds, 20-client/5-active, batch 4,
lr 1e-6, ZO two-sided perturbation radius mu 1e-3, seed 0/1/2,
50,000 training forwards per group, constant
schedule. The formal matrix contains THAP, FedMeZO, FedKSeed, and DeComFL
on SST-2, SST-5, MNLI matched, RTE, and QNLI. Learning rate and every
training scalar are unchanged from the source matrix. Evaluation batch size
is taken per task from the source config.
"""
from pathlib import Path

TAG = "bfic_glue_500b4_decaytrust_sst2_main_20261212"
SOURCE = "opt_glue_pair_label50c200_20261205"
# This isolated run changes only the innovation-selection controller. Historical
# baselines and the THAP v2 run remain separate comparison records.
FORMAL_ARMS = ("bfic_decaytrust",)
ARMS = FORMAL_ARMS
TASKS = ("sst2",)

# Causal-label pair scoring is the 20c5a500 norm for the three sentence-pair
# tasks: the prompt ends in a newline and the label token has no leading space.
# SST-2 / SST-5 keep the legacy suffix prompt. This is a data-format setting,
# not a training scalar; it must match the historical matrix exactly.
PAIR_SCORING = "causal_label"

DATA_SHA256 = {
    "sst2": {
        "opt_sst2_v1/assets/sst2/train.parquet": "66a253e67968acfabcbe49dbe9da964b42ac1c851c40ab760e8c8942efdb3229",
        "opt_sst2_v1/assets/sst2/validation.parquet": "a1371f3b3a7b0bcefa8388799a9359dc3ce76c349cc0079507a7991364fd2a9b",
    },
    "sst5": {
        "acl_table1/inputs/sst5/train.jsonl": "46bde4fb5abc93ffbadfa9a9f67de17c08a2f535cfb5756c59188d070434f433",
        "acl_table1/inputs/sst5/validation.jsonl": "4369df4d4229e736fa734af49b342c7d6002c4d8514d9c206a5aa26edc620b79",
    },
    "mnli": {
        "opt_glue_dense_v1/inputs/mnli/train.parquet": "49a4a5508b89b8fed2c6e81d2c47d00f4759050a7048c6cc5d95d31122ced3c1",
        "opt_glue_dense_v1/inputs/mnli/validation_matched.parquet": "7f918c09d9c35446b8e8f06a5672f8ab704e2897fecbf52e2e154141f3d7c421",
    },
    "rte": {
        "opt_glue_dense_v1/inputs/rte/train.parquet": "a6252ab17015d718f6de1effe0980f7b158df63e3d16207cd8bd396b608e5147",
        "opt_glue_dense_v1/inputs/rte/validation.parquet": "fb2aa2e04f551133ba663617a15ae133dc22b0f6a969bc0629b5ea6003ee9cf8",
    },
    "qnli": {
        "acl_table1/inputs/qnli/train.parquet": "ebc7cb70a5bbde0b0336c3d51f31bb4df4673e908e8874b090b52169b1365c6c",
        "acl_table1/inputs/qnli/validation.parquet": "e69311b81dc65589286091d9905a27617a90436dd215c7a59832fa8f4f336169",
    },
}

# ---- formal protocol (task section 2) ----
CLIENTS = 20
ACTIVE = 5
LOCAL_STEPS = 10
BATCH_SIZE = 4
ALPHA = 1.0
LR = 1e-6
# Two-sided ZO perturbation radius. This is not a FedProx coefficient.
MU = 1e-3
ROUNDS = 500
SEEDS = (0,)
EVAL_EVERY = 25
EVAL_BATCH_SIZE = 64
WEIGHT_DTYPE = "fp32"
MAX_TOKENS = 128
DIRECTIONS = 1
CENTER_FORWARDS_PER_STEP = 0
SCHEDULE = "constant"
PROBE_RESTORE = "exact_fp32"
CLIENT_SAMPLING = "uniform_without_replacement_sorted"
CLIENT_SAMPLING_RNG = 7341
AGGREGATION = "mean_fp32_client_deltas"
PARAMETERS = 1_315_758_080
UPSTREAM = "7fbab7725ae54c71f64019598da5b9c5d77656d8"

# ---- BFIC-DecayTrust algorithm constants ----
K = 8
FEATURE_DIM = 64
N_CANDIDATES = 100
IN_COORDS = 8
RHO = 0.50
GAMMA = 0.15
BETA = 0.85
LAMBDA_GRAM = 1e-2
LAMBDA_NOVELTY = 0.25
EPS_FEATURE = 1e-8
EPS_NORM = 1e-12
GREEDY_FRACTION = 0.80
KAPPA_UNC = 1.0

# Monotone upper envelope for greedy innovation selection. The realized
# probability is this cap multiplied by evidence-based confidence terms.
GREEDY_CAP_MAX = 0.70
GREEDY_CAP_MIN = 0.05
GREEDY_CAP_WARM_ROUNDS = 10
GREEDY_CAP_TAU = 130.0

# online predictor: damped ridge / RLS in 64-dim functional space
RIDGE_LAMBDA = 1e-2
RIDGE_FORGET = 0.995
RIDGE_MIN_SAMPLES = 8
RIDGE_SIGMA2 = 1.0

# low-dimensional Bayesian state
PRIOR_VAR_H = 1e4
PRIOR_VAR_R = 1e4
R_OBS = 1.0
Q_PROCESS_PER_ROUND = 1e2
MEAN_DECAY_TAU = 20.0
W_CLIP = 2.0
AGE_TAU = 20.0
KALMAN_JITTER = 1e-9

# audit step (fixed trigger, never uses validation)
AUDIT_BOOTSTRAP_STEPS = 20
AUDIT_BOOTSTRAP_EVERY = 5
AUDIT_PERIOD = 10
AUDIT_FIXED_PERIOD = 10
AUDIT_TRACE_RATIO = 0.60
AUDIT_RANK_GAP = 2
AUDIT_ERROR_RATIO = 1.5
AUDIT_MIN_CODES = 2

# activation cache
CACHE_STALE_ROUNDS = 1
CACHE_STALE_CONFIDENCE = 0.5
CACHE_FRESH_CONFIDENCE = 1.0

# history admission and predictor fallback
CODE_MIN_LIFETIME = 80
CODE_ADMISSION_COOLDOWN = 20
CODE_ADMISSION_MIN_INNOVATION = 0.05
CODE_ADMISSION_MAX_ABS_CORRELATION = 0.98
PREDICTOR_WINDOW = 16
PREDICTOR_MIN_EXPLORATION = 8
PREDICTOR_BAD_STREAK = 3
PREDICTOR_GOOD_STREAK = 3
PREDICTOR_GATE_STEP = 0.25
PREDICTOR_GREEDY_MIN_GATE = 0.50
INNOVATION_ADV_MARGIN = 0.05
SIGNAL_WINDOW = 16
SIGNAL_MIN_SAMPLES = 8
SIGNAL_SNR_FLOOR = 0.50
SIGNAL_SNR_SCALE = 1.50
HISTORY_TRUST_BAD_NIS = 9.0
HISTORY_TRUST_GOOD_NIS = 2.0
HISTORY_TRUST_DECAY = 0.10
HISTORY_TRUST_RECOVERY = 0.05
IDENTIFICATION_NEED_UNCERTAINTY = 0.35
IDENTIFICATION_NEED_BAD_AUDIT = 0.50
R_SAMPLE_FLOOR = 1e-4
R_SAMPLE_CEILING = 100.0
FEATURE_SCALE_FLOOR = 1e-8

# eviction
EVICT_REDUNDANCY = 0.50
EVICT_AGE = 0.30
EVICT_UNCERTAINTY = 0.20
EVICT_RECENCY = 0.10

# RNG stream tags (independent of the training direction stream)
POOL_TAG = 0xBF1C00
SIGN_TAG = 0x51A700
EPSILON_TAG = 0xA0D170
GREEDY_TAG = 0x6EED40
RANDOM_TAG = 0x2A4D00
PROBE_TAG = 0xB10C40
SAMPLE_TAG = 0x5A4B00

# norm calibration
NORM_SAMPLE_PER_BLOCK = 32
NORM_SAMPLE_STRIDE = 1_000_003

PROTOCOL_KEYS = ("model", "weight_dtype", "local_steps", "batch_size", "alpha",
                 "lr", "mu", "directions", "center_forwards_per_step", "schedule",
                 "probe_restore")
PROTOCOL_VALUES = ("opt", "fp32", 10, 4, 1.0, 1e-6, 1e-3, 1, 0, "constant", "exact_fp32")
EVAL_ROUNDS = (0, 1, 25, 50, 75, 100, 125, 150, 175, 200,
               225, 250, 275, 300, 325, 350, 375, 400, 425, 450,
               475, 500)


def build_config(source_dir, seed, arm, task):
    """Assemble the resolved configuration for one of the five GLUE tasks."""
    import json
    if task not in TASKS:
        raise RuntimeError(f"unsupported task: {task}")
    if arm not in ARMS:
        raise RuntimeError(f"unsupported arm: {arm}")
    cfg = json.loads((Path(source_dir) / "opt_glue_clients200.json").read_text())
    setups = cfg.pop("tasks")
    setup = setups[task]
    cfg.update(setup)
    cfg.update(
        task=task, seed=seed, arm=arm, rounds=ROUNDS,
        clients=CLIENTS, active=ACTIVE, local_steps=LOCAL_STEPS,
        batch_size=BATCH_SIZE, alpha=ALPHA, lr=LR, mu=MU,
        weight_dtype=WEIGHT_DTYPE, max_tokens=MAX_TOKENS,
        directions=DIRECTIONS, center_forwards_per_step=CENTER_FORWARDS_PER_STEP,
        schedule=SCHEDULE, probe_restore=PROBE_RESTORE,
        eval_every=EVAL_EVERY, eval_batch_size=int(setup["eval_batch_size"]),
        client_sampling=CLIENT_SAMPLING, client_sampling_rng=CLIENT_SAMPLING_RNG,
        aggregation=AGGREGATION, upstream=UPSTREAM,
    )
    cfg["data_sha256"] = dict(DATA_SHA256[task])
    cfg["blocks"] = 20
    if task in ("mnli", "rte", "qnli"):
        cfg["pair_scoring"] = PAIR_SCORING
    else:
        cfg.pop("pair_scoring", None)
    cfg["bfic"] = dict(
        K=K, feature_dim=FEATURE_DIM, n_candidates=N_CANDIDATES, in_coords=IN_COORDS,
        rho=RHO, gamma=GAMMA, beta=BETA, lambda_gram=LAMBDA_GRAM,
        lambda_novelty=LAMBDA_NOVELTY, greedy_fraction=GREEDY_FRACTION,
        kappa_unc=KAPPA_UNC, ridge_lambda=RIDGE_LAMBDA, ridge_forget=RIDGE_FORGET,
        ridge_min_samples=RIDGE_MIN_SAMPLES, prior_var_h=PRIOR_VAR_H,
        prior_var_r=PRIOR_VAR_R, r_obs=R_OBS,
        q_process_per_round=Q_PROCESS_PER_ROUND, mean_decay_tau=MEAN_DECAY_TAU,
        w_clip=W_CLIP, age_tau=AGE_TAU,
        audit_bootstrap_steps=AUDIT_BOOTSTRAP_STEPS,
        audit_bootstrap_every=AUDIT_BOOTSTRAP_EVERY, audit_period=AUDIT_PERIOD,
        audit_fixed_period=AUDIT_FIXED_PERIOD,
        audit_trace_ratio=AUDIT_TRACE_RATIO, audit_rank_gap=AUDIT_RANK_GAP,
        audit_error_ratio=AUDIT_ERROR_RATIO, audit_min_codes=AUDIT_MIN_CODES,
        cache_stale_rounds=CACHE_STALE_ROUNDS,
        cache_stale_confidence=CACHE_STALE_CONFIDENCE,
        cache_fresh_confidence=CACHE_FRESH_CONFIDENCE,
        code_min_lifetime=CODE_MIN_LIFETIME,
        code_admission_min_innovation=CODE_ADMISSION_MIN_INNOVATION,
        code_admission_max_abs_correlation=CODE_ADMISSION_MAX_ABS_CORRELATION,
        predictor_window=PREDICTOR_WINDOW,
        predictor_min_exploration=PREDICTOR_MIN_EXPLORATION,
        predictor_bad_streak=PREDICTOR_BAD_STREAK,
        predictor_good_streak=PREDICTOR_GOOD_STREAK,
        predictor_gate_step=PREDICTOR_GATE_STEP,
        predictor_greedy_min_gate=PREDICTOR_GREEDY_MIN_GATE,
        greedy_cap_max=GREEDY_CAP_MAX, greedy_cap_min=GREEDY_CAP_MIN,
        greedy_cap_warm_rounds=GREEDY_CAP_WARM_ROUNDS,
        greedy_cap_tau=GREEDY_CAP_TAU,
        signal_window=SIGNAL_WINDOW, signal_min_samples=SIGNAL_MIN_SAMPLES,
        signal_snr_floor=SIGNAL_SNR_FLOOR, signal_snr_scale=SIGNAL_SNR_SCALE,
        code_admission_cooldown=CODE_ADMISSION_COOLDOWN,
        innovation_adv_margin=INNOVATION_ADV_MARGIN,
        history_trust_bad_nis=HISTORY_TRUST_BAD_NIS,
        history_trust_good_nis=HISTORY_TRUST_GOOD_NIS,
        r_sample_floor=R_SAMPLE_FLOOR,
        r_sample_ceiling=R_SAMPLE_CEILING,
        candidate_pool="base_seed_plus_99_deterministic_distinct_seeds",
        greedy_rule="p_cap(round) times innovation_skill times signal_confidence, with uniform random fallback",
        norm_rule="one shared c_t=1/sqrt(mean(q_raw[sample]^2)+eps) for history and innovation terms",
        kalman_rule="audit history-only; innovation uses augmented [h_1..h_K,r_new] then marginalises unadmitted r_new",
        audit_rule="fixed every 10 local steps plus pre-registered identification-need triggers",
        history_rule="separate history_trust and innovation_skill gates, 80-step minimum lifetime, 20-step admission cooldown",
        feature_rule="fixed per-client scale established from first valid cache, no per-seed normalization",
        residual_rule="innovation residual target (y-history_prediction)/(beta*epsilon), only on valid prequential features",
    )
    protocol = tuple(cfg[key] for key in PROTOCOL_KEYS)
    if protocol != PROTOCOL_VALUES:
        raise RuntimeError(f"unexpected comparison protocol: {protocol}")
    if task in ("mnli", "rte", "qnli") and cfg.get("pair_scoring") != PAIR_SCORING:
        raise RuntimeError(f"pair scoring must be {PAIR_SCORING} for {task}")
    if task in ("sst2", "sst5") and "pair_scoring" in cfg:
        raise RuntimeError(f"{task} must keep the legacy suffix prompt")
    if cfg["data_sha256"] != DATA_SHA256[task]:
        raise RuntimeError("data asset hash table does not match the historical matrix")
    return cfg
