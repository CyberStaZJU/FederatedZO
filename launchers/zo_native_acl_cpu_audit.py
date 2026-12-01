"""Read an OPT ACL checkpoint and estimate sampled updates without occupying a GPU."""
import argparse
import json
import math
import sqlite3
from pathlib import Path

import numpy as np


def normals(seeds, coords):
    """Philox-4x32-10 and Box–Muller, as in the independent CUDA coordinate oracle."""
    mask = np.uint64(0xffffffff)
    a, b = coords & mask, coords >> 32
    c = d = np.uint64(0)
    k, h = seeds[:, None] & mask, seeds[:, None] >> 32
    for _ in range(10):
        p = np.uint64(0xD2511F53) * a
        q = np.uint64(0xCD9E8D57) * c
        a, b, c, d = (q >> 32) ^ b ^ k, q & mask, (p >> 32) ^ d ^ h, p & mask
        k, h = (k + 0x9E3779B9) & mask, (h + 0xBB67AE85) & mask

    def uniform(x):
        return np.minimum(x, mask-x).astype(np.float64) * 4.6566127342e-10

    return np.sqrt(-2*np.log(np.maximum(1e-7, uniform(a)))) * np.cos(2*np.pi*uniform(b))


def sample_weights(folder, coords, expected_size):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(folder, local_files_only=True))
        model.tie_weights()
    path = folder / "pytorch_model.bin"
    try:
        ckpt = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    except RuntimeError as exc:
        if "mmap" not in str(exc):
            raise
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    start = 0
    w = np.empty(len(coords), dtype=np.float32)
    for name, par in model.named_parameters():
        stop = start + par.numel()
        picked = (coords >= start) & (coords < stop)
        if picked.any():
            idx = torch.from_numpy((coords[picked]-start).astype(np.int64))
            w[picked] = ckpt[name].reshape(-1)[idx].float().numpy()
        start = stop
    assert start == expected_size
    return w


def audit(db, folder, count):
    get = lambda key: json.loads(db.execute("select value from records where name=?", (key,)).fetchone()[0])
    assert db.execute("pragma quick_check").fetchone() == ("ok",)
    manifest = get("manifest")
    cfg = manifest["config"]
    assert (manifest["model"], manifest["task"], manifest["method"]) == ("opt", "sst2", "ours")
    assert cfg["server_rule"] == "eq6_literal"
    size = manifest["size"]
    n, q, e = cfg["models"]["opt"], cfg["directions"], cfg["local_steps"]
    coords = np.random.default_rng(20261201).choice(size, count, replace=False).astype(np.uint64)
    w0 = sample_weights(folder, coords, size)
    w, m, v = w0.copy(), np.zeros(count), np.zeros(count)
    norm = math.sqrt(size)  # Norms were not checkpointed. Concentration controls this approximation.
    print("coordinates", count, "sqrt(d)", norm, "median FP32 spacing", np.median(abs(np.spacing(w0))))
    changes, local = 0, []
    for t in range(1, cfg["rounds"]+1):
        g = np.zeros(count)
        for i in range(n):
            packet = get(f"c/{t}/{i}")
            seeds = np.asarray(packet["seeds"], dtype=np.uint64)
            slopes = np.asarray(packet["slopes"])
            assert seeds.shape == slopes.shape == (e, q)
            z = normals(seeds.ravel(), coords)
            g += slopes.ravel() @ z
            if t == 1:
                dw = -cfg["lr"] * (slopes[0] @ z[:q]) / (q*norm)
                local.extend(abs(dw))
                changes += np.count_nonzero(w0 + dw.astype(np.float32) != w0)
        g /= n*q*norm*cfg["mu"]
        beta1, beta2 = cfg["beta_series"][t-1]
        m = beta1*m + (1-beta1)*g
        v = beta2*v + (1-beta2)*g*g
        step = -cfg["lr"] * m/np.sqrt(v+cfg["epsilon"])
        before = w.copy()
        w += step.astype(np.float32)
        if t in (1, 5, 25, 50):
            print("round", t, "median abs g", np.median(abs(g)), "median v/eps",
                  np.median(v/cfg["epsilon"]), "max v/eps", np.max(v/cfg["epsilon"]),
                  "median abs server step", np.median(abs(step)), "changed coords",
                  np.count_nonzero(w != before), "median abs net movement", np.median(abs(w-w0)))
    print("round1 first local step client-coordinates",len(local),"changed",changes,
          "median abs update",np.median(local),"max abs update",np.max(local))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--coordinates", type=int, default=128)
    args = p.parse_args()
    with sqlite3.connect(args.checkpoint.resolve().as_uri()+"?mode=ro", uri=True) as db:
        audit(db, args.weights, args.coordinates)
