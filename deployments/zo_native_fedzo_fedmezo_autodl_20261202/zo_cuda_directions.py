"""Counter-addressed Gaussian directions for full and strided CUDA probes."""
import math
from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _apply(out, seeds, coeffs, count, start, q, regular, n, block,
           MASKED: tl.constexpr, ADD: tl.constexpr, B: tl.constexpr):
    k = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    if MASKED:
        r = regular.to(tl.int64)
        ix = tl.where(k < r, k * n + block, r * n + k - r)
    else:
        ix = start + k
    value = tl.full((B,), 0, tl.float32)
    for j in range(q):
        seed = tl.load(seeds + j)
        z = tl.randn(seed, ix.to(tl.uint64))
        value += z * tl.load(coeffs + j)
    if ADD:
        pos = ix
        value += tl.load(out + pos, mask=k < count, other=0).to(tl.float32)
    else:
        pos = k
    tl.store(out + pos, value, mask=k < count)


@triton.jit
def _norm(partials, seed, size, B: tl.constexpr):
    group = tl.program_id(0)
    k = group.to(tl.int64) * B + tl.arange(0, B)
    acc = tl.full((B,), 0, tl.float32)
    for j in range(tl.cdiv(size, B * tl.num_programs(0))):
        ix = k + j * (B * tl.num_programs(0).to(tl.int64))
        z = tl.randn(seed, ix.to(tl.uint64))
        acc += tl.where(ix < size, z*z, 0.)
    tl.store(partials + group, tl.sum(acc.to(tl.float64), 0))


class CudaDirections:
    def __init__(self, size, dtype, device, width=1 << 22):
        self.size, self.dtype, self.device, self.width = size, dtype, device, width

    def tiles(self):
        for start in range(0, self.size, self.width):
            yield slice(start, min(self.size, start + self.width))

    def slices(self, tile, block, n):
        if block is None:
            yield slice(None)
            return
        stop = self.size // n * n
        first = (block - tile.start) % n
        limit = min(tile.stop, stop) - tile.start
        if first < limit:
            yield slice(first, limit, n)
        if block == n - 1 and tile.stop > stop:
            yield slice(max(0, stop - tile.start), None)

    def snapshot(self, weights, block, n):
        return [weights[tile][s].to('cpu', copy=True)
                for tile in self.tiles() for s in self.slices(tile, block, n)]

    @lru_cache(maxsize=8192)
    def norm(self, seed):
        groups = min(8192, triton.cdiv(self.size, 1024))
        partials = torch.empty(groups, device=self.device, dtype=torch.float64)
        _norm[(groups,)](partials, int(seed), self.size, B=1024, enable_fp_fusion=False)
        return math.sqrt(partials.sum().item())

    def pack(self, terms):
        seeds, coeffs = zip(*terms)
        return (torch.tensor(seeds, device=self.device, dtype=torch.int64),
                torch.tensor(coeffs, device=self.device, dtype=torch.float32))

    def _tile(self, tile, packed):
        length = tile.stop - tile.start
        result = torch.empty(length, device=self.device, dtype=torch.float32)
        _apply[(triton.cdiv(length, 512),)](result, *packed, length, tile.start,
            packed[0].numel(), 0, 1, 0, False, False, B=512, enable_fp_fusion=False)
        return result

    def combine(self, tile, terms):
        return self._tile(tile, self.pack(terms)).cpu()

    def apply(self, weights, terms, block=None, n=1, anchor=None):
        if not terms:
            return
        packed = self.pack(terms)
        if weights.is_cuda and anchor is None:
            regular, tail = divmod(self.size, n)
            count = self.size if block is None else regular + (tail if block == n-1 else 0)
            if count:
                _apply[(triton.cdiv(count, 512),)](weights, *packed, count, 0,
                    len(terms), regular, n, block or 0, block is not None, True,
                    B=512, enable_fp_fusion=False)
            return
        saved = iter(anchor) if anchor is not None else None
        for tile in self.tiles():
            delta = self._tile(tile, packed)
            for s in self.slices(tile, block, n):
                dst = weights[tile][s]
                if saved is not None:
                    dst.copy_(next(saved))
                dst.add_(delta[s].to(dst.device))
