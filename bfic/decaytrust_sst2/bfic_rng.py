"""Counter-addressed sparse RNG primitives for BFIC.

All random elements are produced by the SAME Triton call as the full probe:
`tl.randn(seed, global_flat_index)`. The full probe in zo_cuda_directions.py
uses `ix = start + k` with start=0 for an unmasked apply, so a sparse
reconstruction at the same global flat index is bit-identical. No second RNG
is introduced and no full-length direction tensor is materialised for the
100 candidates.
"""
import numpy as np
import torch
import triton
import triton.language as tl

from bfic_config import (N_CANDIDATES, POOL_TAG, EPS_NORM, NORM_SAMPLE_STRIDE,
                         NORM_SAMPLE_PER_BLOCK)


@triton.jit
def _batch_sparse(out, seeds, idx, M, B: tl.constexpr):
    j = tl.program_id(0)
    k = tl.program_id(1) * B + tl.arange(0, B)
    seed = tl.load(seeds + j)
    ix = tl.load(idx + k, mask=k < M, other=0).to(tl.uint64)
    z = tl.randn(seed, ix)
    tl.store(out + j * M + k, z, mask=k < M)


@triton.jit
def _combined_sparse(out, seeds, coeffs, q, idx, M, B: tl.constexpr):
    k = tl.program_id(0) * B + tl.arange(0, B)
    ix = tl.load(idx + k, mask=k < M, other=0).to(tl.uint64)
    value = tl.full((B,), 0, tl.float32)
    for j in range(q):
        seed = tl.load(seeds + j)
        value += tl.randn(seed, ix) * tl.load(coeffs + j)
    tl.store(out + k, value, mask=k < M)


class SparseDirections:
    """Sparse counter-addressed reconstruction on the same global flat layout."""

    def __init__(self, size, device="cuda", block=512):
        self.size = int(size)
        self.device = torch.device(device)
        self.block = int(block)

    def sparse_values(self, seeds, indices, coeffs=None):
        """Return (len(seeds), len(indices)) values of sum_j c_j Z(seed_j)[idx]."""
        idx = torch.as_tensor(np.asarray(indices, dtype=np.int64),
                              device=self.device, dtype=torch.int64)
        seeds_t = torch.as_tensor(np.asarray(seeds, dtype=np.int64),
                                  device=self.device, dtype=torch.int64)
        M, n = idx.numel(), seeds_t.numel()
        if coeffs is None:
            out = torch.empty((n, M), device=self.device, dtype=torch.float32)
            _batch_sparse[(n, triton.cdiv(M, self.block))](
                out, seeds_t, idx, M, B=self.block, enable_fp_fusion=False)
            return out
        coeffs_t = torch.as_tensor(np.asarray(coeffs, dtype=np.float32),
                                   device=self.device, dtype=torch.float32)
        if coeffs_t.numel() != n:
            raise ValueError("coeffs must match seeds")
        out = torch.empty(M, device=self.device, dtype=torch.float32)
        _combined_sparse[(triton.cdiv(M, self.block),)](
            out, seeds_t, coeffs_t, n, idx, M, B=self.block,
            enable_fp_fusion=False)
        return out

    def norm_scale(self, terms, sample_indices, block_bounds):
        """c_t = 1/sqrt(mean(q_raw[idx]^2)+eps); also per-block sampled variance."""
        seeds = [int(s) for s, _ in terms]
        coeffs = [float(c) for _, c in terms]
        values = self.sparse_values(seeds, sample_indices, coeffs)
        squared = values.double().square()
        mean = squared.mean().item()
        if not np.isfinite(mean) or mean <= 0:
            raise FloatingPointError("degenerate direction sample for norm calibration")
        c_t = 1.0 / np.sqrt(mean + EPS_NORM)
        per_block = []
        for name, lo, hi in block_bounds:
            section = squared[lo:hi]
            per_block.append((name, float(section.mean().item()) if section.numel() else 0.0))
        return float(c_t), float(mean), per_block


def make_pool(base_seed, n=N_CANDIDATES):
    """Deterministic 100 distinct seeds; candidate 0 is the baseline direction."""
    base = int(base_seed)
    rng = np.random.default_rng([base, POOL_TAG])
    draw = rng.choice(2**31 - 1, size=n * 2, replace=False)
    out, seen = [base], {base}
    for value in draw:
        value = int(value)
        if value not in seen:
            out.append(value)
            seen.add(value)
        if len(out) == n:
            break
    if len(out) != n or len(set(out)) != n:
        raise RuntimeError("failed to build a distinct candidate pool")
    return out


def stream(seed, round_number, slot, step, tag):
    """Independent RNG stream for signs / decisions (never the direction stream)."""
    return np.random.default_rng([int(seed), int(round_number), int(slot),
                                  int(step), int(tag)])


def build_sample_indices(blocks, size, per_block=NORM_SAMPLE_PER_BLOCK):
    """Stratified fixed coordinates: every parameter block plus a global sweep."""
    pieces, bounds = [], []
    cursor = 0
    for b in blocks:
        count = min(per_block, b["numel"])
        local = np.linspace(0, b["numel"] - 1, count, dtype=np.int64)
        idx = local + b["offset"]
        pieces.append(idx)
        bounds.append((b["name"], cursor, cursor + len(idx)))
        cursor += len(idx)
    sweep = np.arange(0, size, NORM_SAMPLE_STRIDE, dtype=np.int64)
    pieces.append(sweep)
    bounds.append(("global_sweep", cursor, cursor + len(sweep)))
    return np.concatenate(pieces), bounds
