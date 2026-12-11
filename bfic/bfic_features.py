"""Block layout, activation cache and blockwise functional-response features.

The functional feature is NOT a slice of the whole-model Gaussian vector.
For a probe (linear block l, output row o, input columns I) it is

    phi_l(seed) = sum_{i in I} Z_l(seed)[o, i] * x_l[i] / sqrt(|I|)

where x_l is the compressed centre activation obtained from the two normal
perturbed training forwards of the PREVIOUS local step. Z_l is reconstructed
sparsely at global flat indices offset_l + o*in_features + i, using the same
counter-addressed tl.randn call as the full probe.
"""
import hashlib
import re

import numpy as np
import torch

from bfic_config import (FEATURE_DIM, IN_COORDS, PROBE_TAG, LAMBDA_GRAM,
                         EPS_FEATURE, CACHE_STALE_ROUNDS,
                         CACHE_STALE_CONFIDENCE, CACHE_FRESH_CONFIDENCE)

LINEAR_ROLES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                "self_attn.out_proj", "fc1", "fc2")


def inspect_layout(model, flat):
    """Enumerate every parameter and every scoreable Linear weight in flat order."""
    all_params, linear_blocks = [], []
    offset = 0
    for name, param in model.named_parameters():
        start, stop = offset, offset + param.numel()
        if (param.device != flat.device or param.dtype != flat.dtype
                or not param.is_contiguous()
                or param.storage_offset() != flat.storage_offset() + offset
                or param.untyped_storage().data_ptr() != flat.untyped_storage().data_ptr()):
            raise ValueError(f"unexpected flat storage layout for {name}")
        all_params.append(dict(name=name, offset=start, numel=param.numel(),
                               shape=tuple(param.shape)))
        layer = re.match(r"model\.decoder\.layers\.(\d+)\.", name)
        if (layer and param.ndim == 2 and name.endswith(".weight")
                and any(role in name for role in LINEAR_ROLES)):
            linear_blocks.append(dict(
                name=name[:-7], offset=start, numel=param.numel(),
                shape=tuple(param.shape), layer=int(layer[1]),
                role=next(role for role in LINEAR_ROLES if role in name)))
        offset = stop
    if offset != flat.numel():
        raise ValueError("layout does not cover the flat parameter vector")
    return all_params, linear_blocks


def build_probes(linear_blocks, n=FEATURE_DIM, in_coords=IN_COORDS):
    """Pick n Linear probes and assign them to two scoring-aligned groups.

    The feature dimension stays fixed at ``n``.  Alternating probes between
    the score-token and context groups preserves layer/role coverage while
    retaining a small amount of position structure in the sketch.
    """
    if not linear_blocks:
        raise ValueError("no scoreable Linear blocks")
    order = sorted(linear_blocks, key=lambda b: (b["layer"], b["role"]))
    picks = np.linspace(0, len(order) - 1, min(n, len(order)), dtype=np.int64)
    chosen = [order[int(i)] for i in picks]
    # if fewer than n blocks exist, repeat with different output rows
    while len(chosen) < n:
        chosen.append(order[len(chosen) % len(order)])
    rng = np.random.default_rng(PROBE_TAG)
    probes = []
    for p, block in enumerate(chosen[:n]):
        out_dim, in_dim = block["shape"]
        out_row = int(rng.integers(0, out_dim))
        cols = rng.choice(in_dim, size=min(in_coords, in_dim), replace=False)
        probes.append(dict(
            index=p, block=block["name"], offset=block["offset"],
            in_features=in_dim, out_features=out_dim,
            out_row=out_row, in_cols=np.sort(cols.astype(np.int64)),
            group="score" if p % 2 == 0 else "context"))
    return probes


def probe_flat_indices(probes):
    """Global flat index of every (probe, input column) random element."""
    out = []
    for probe in probes:
        for col in probe["in_cols"]:
            out.append(probe["offset"] + probe["out_row"] * probe["in_features"] + int(col))
    return np.asarray(out, dtype=np.int64)


class ActivationCache:
    """Compressed centre activations from the two normal training forwards."""

    def __init__(self, model, probes, last_active_round=0):
        self.probes = probes
        self.n = len(probes)
        self.width = len(probes[0]["in_cols"])
        self.values = np.zeros((self.n, self.width), dtype=np.float64)
        self.acc = np.zeros((self.n, self.width), dtype=np.float64)
        self.count_per_probe = np.zeros(self.n, dtype=np.int64)
        self.count = 0
        self.enabled = False
        self.valid = False
        self.last_active_round = int(last_active_round)
        self.current_round = int(last_active_round)
        self.confidence = 0.0
        self.feature_masks = None
        self.last_group_counts = {"score": 0, "context": 0}
        self._handles = []
        modules = dict(model.named_modules())
        for probe in probes:
            module = modules.get(probe["block"])
            if module is None or not isinstance(module, torch.nn.Linear):
                raise ValueError(f"probe module not Linear: {probe['block']}")
            self._handles.append(module.register_forward_hook(
                self._make_hook(probe["index"])))

    def _make_hook(self, index):
        cols = torch.as_tensor(self.probes[index]["in_cols"], dtype=torch.long)

        def hook(module, inputs, output):
            if not self.enabled or not inputs:
                return
            x = inputs[0].detach()
            flat = x.reshape(-1, x.shape[-1])
            token_shape = x.shape[:-1]
            mask = None if self.feature_masks is None else self.feature_masks.get(
                self.probes[index].get("group", "score"))
            if mask is None:
                mask = torch.ones(token_shape, dtype=torch.bool, device=x.device)
            else:
                mask = mask.to(device=x.device, dtype=torch.bool)
                if x.ndim == 2 and mask.numel() == x.shape[0]:
                    mask = mask.reshape(-1)
                if tuple(mask.shape) != tuple(token_shape):
                    raise ValueError(
                        f"feature mask shape {tuple(mask.shape)} does not match "
                        f"activation shape {tuple(token_shape)} for {self.probes[index]['block']}"
                    )
            selected = flat.index_select(1, cols.to(flat.device))
            selected = selected[mask.reshape(-1)].float()
            if selected.numel() == 0:
                return
            self.acc[index] += selected.sum(0).cpu().numpy().astype(np.float64)
            self.count_per_probe[index] += int(selected.shape[0])
        return hook

    def begin_forwards(self, feature_masks=None):
        self.acc.fill(0.0)
        self.count_per_probe = np.zeros(self.n, dtype=np.int64)
        self.feature_masks = feature_masks
        self.enabled = True

    def end_forwards(self, round_number):
        self.enabled = False
        if np.any(self.count_per_probe > 0):
            denom = np.maximum(self.count_per_probe, 1)[:, None]
            self.values = self.acc / denom
            self.valid = True
            self.last_active_round = int(round_number)
            self.current_round = int(round_number)
            self.confidence = CACHE_FRESH_CONFIDENCE
            group_counts = {}
            for group in ("score", "context"):
                counts = [self.count_per_probe[i] for i, probe in enumerate(self.probes)
                          if probe.get("group", "score") == group]
                group_counts[group] = int(round(float(np.mean(counts)))) if counts else 0
            self.last_group_counts = group_counts
        else:
            self.valid = False
            self.confidence = 0.0
            self.last_group_counts = {"score": 0, "context": 0}
        self.feature_masks = None

    def step_confidence(self, round_number):
        gap = int(round_number) - self.last_active_round
        if not self.valid or gap > CACHE_STALE_ROUNDS:
            return 0.0, True
        if gap >= 1:
            return CACHE_STALE_CONFIDENCE, False
        return CACHE_FRESH_CONFIDENCE, False

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def digest(self):
        return hashlib.sha256(self.values.tobytes()).hexdigest()


def feature_matrix(sparse, pool, probes, flat_indices, cache_values, confidence=1.0):
    """Return RAW additive functional features.

    The map Z -> phi is linear, so phi(sum_i a_i Z_i) = sum_i a_i phi(Z_i)
    holds exactly for these rows. Any normalisation therefore has to be a
    single scalar shared by every candidate and by the stored history rows of
    the same step; the caller applies it (see compose_features). Dividing each
    candidate by its own norm would break additivity, and dividing by a
    data-dependent per-probe scale changes the absolute feature magnitude that
    the ridge predictor was fitted on, which makes the 66-dimensional
    regression ill-posed at small sample counts.
    """
    z = sparse.sparse_values(pool, flat_indices).float()  # (n_cand, n_probes*width)
    n = z.shape[0]
    width = len(probes[0]["in_cols"])
    z = z.reshape(n, len(probes), width).double()
    # ``confidence`` is retained for call compatibility.  It is applied by
    # the caller after this shared scale is formed.  Applying it here would
    # be cancelled by the same scalar normalization and make 0.5 identical
    # to 1.0.
    x = torch.as_tensor(np.asarray(cache_values, dtype=np.float64),
                        device=z.device, dtype=torch.float64).reshape(1, len(probes), width)
    phi = (z * x).sum(-1) / np.sqrt(width)  # (n_cand, n_probes)
    phi = torch.nan_to_num(phi, nan=0.0, posinf=0.0, neginf=0.0)
    return phi.cpu().numpy()


def scoring_feature_masks(enc):
    """Return masks aligned with the task's score-producing hidden states.

    The formal causal-label scorer reads the last non-padding hidden state.
    Legacy suffix scoring reads the same position.  The older pair scorer
    consumes every non-padding predictor position from ``answer_start``.
    ``context`` keeps the remaining non-padding positions as a second group.
    """
    attention = enc["attention_mask"].bool()
    batch, width = attention.shape
    positions = torch.arange(width, device=attention.device).view(1, width)
    if "answer_start" in enc:
        valid = torch.zeros_like(attention)
        if width > 1:
            valid[:, :-1] = attention[:, 1:]
        score = ((positions + 1) >= enc["answer_start"].view(-1, 1)) & valid
    else:
        last = attention.long().sum(1).clamp_min(1) - 1
        score = torch.zeros_like(attention)
        score.scatter_(1, last.view(-1, 1), True)
        valid = attention
    context = valid & ~score
    empty = ~context.any(dim=1)
    if empty.any():
        context[empty] = score[empty]
    if score.shape != (batch, width) or context.shape != (batch, width):
        raise ValueError("invalid scoring feature mask shape")
    return {"score": score, "context": context}


def compose_scale(candidates):
    """One scalar, shared by all candidates and by the history rows.

    Using the root-mean-square of the raw candidate features keeps the design
    matrix at O(1) regardless of the activation magnitude, while remaining
    independent of any individual direction seed. Because the same scalar is
    applied to the history rows as well, the mixture feature is still the exact
    linear combination of the individual direction features.
    """
    values = np.asarray(candidates, dtype=np.float64)
    if values.size == 0:
        return 1.0
    rms = float(np.sqrt(np.mean(values * values)))
    return rms if (np.isfinite(rms) and rms > float(np.sqrt(EPS_FEATURE))) else 1.0


def innovation_scores(features, history, lambda_gram=LAMBDA_GRAM):
    """Regularised residual energy U_j = ||f - Phi a||^2 / (||f||^2 + eps)."""
    f = np.asarray(features, dtype=np.float64)
    phi = np.asarray(history, dtype=np.float64).reshape(-1, f.shape[1])
    f = np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
    phi = np.nan_to_num(phi, nan=0.0, posinf=0.0, neginf=0.0)
    denom = np.einsum("ij,ij->i", f, f) + EPS_FEATURE
    if phi.shape[0] == 0:
        return np.ones(len(f), dtype=np.float64), "empty_dictionary"
    gram = phi @ phi.T
    cross = f @ phi.T
    status = "cholesky_solve"
    coeffs = None
    for jitter in (0.0, 1e-8, 1e-5, 1e-2):
        try:
            g = gram + (lambda_gram + jitter) * np.eye(phi.shape[0])
            coeffs = np.linalg.solve(g, cross.T).T
            status = "cholesky_solve" if jitter == 0.0 else f"jitter_{jitter:g}"
            break
        except np.linalg.LinAlgError:
            continue
    if coeffs is None:
        coeffs = cross @ np.linalg.pinv(gram + lambda_gram * np.eye(phi.shape[0]))
        status = "pinv_fallback"
    residual = f - coeffs @ phi
    score = np.einsum("ij,ij->i", residual, residual) / denom
    score = np.clip(np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0 + 1e-6)
    return score, status


def effective_rank(rows, tol=1e-8):
    if len(rows) < 2:
        return 0
    matrix = np.asarray(rows, dtype=np.float64)
    s = np.linalg.svd(matrix, compute_uv=False)
    if s.size == 0 or s[0] <= 0:
        return 0
    return int(np.sum(s > tol * s[0]))


def standardize(values):
    values = np.asarray(values, dtype=np.float64)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    mean = float(values.mean())
    std = float(values.std())
    if not np.isfinite(std) or std < 1e-12:
        return np.zeros_like(values)
    return (values - mean) / std
