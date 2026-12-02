"""Resume byte ranges and verify the pinned OpenLLaMA checkpoint before use."""
import argparse
import concurrent.futures
import hashlib
import http.client
import os
import shutil
import time
import urllib.request
from pathlib import Path

SIZE = 6853038093
CHUNK = 32 * 1024**2
DIGEST = "32268cfa47263b8abef86c9238e3ec7d64faabde504413b8e0a4d56002d76ec0"
MODEL = "openlm-research/open_llama_3b_v2"
REVISION = "bce5d60d3b0c68318862270ec4e794d83308d80a"
URLS = (
    f"https://www.modelscope.cn/models/{MODEL}/resolve/master/pytorch_model.bin",
    f"https://huggingface.co/{MODEL}/resolve/{REVISION}/pytorch_model.bin",
    f"https://hf-mirror.com/{MODEL}/resolve/{REVISION}/pytorch_model.bin",
)
CONFIG = ("config.json", "generation_config.json", "special_tokens_map.json",
          "tokenizer_config.json", "tokenizer.model")


def fetch(parts, index):
    start = index * CHUNK
    stop = min(start + CHUNK, SIZE)
    path = parts / str(index)
    attempt = 0
    while attempt < 40:
        offset = start + (path.stat().st_size if path.exists() else 0)
        if offset == stop:
            return path
        if offset > stop:
            raise ValueError(f"oversized range {index}")
        url = URLS[attempt % len(URLS)] + f"?range_start={offset}"
        end = min(stop, offset + 4 * 1024**2) - 1
        request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-{end}"})
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                expected = f"bytes {offset}-{end}/{SIZE}"
                if response.headers.get("Content-Range") != expected:
                    raise ValueError("server returned a different range")
                with path.open("ab") as output:
                    shutil.copyfileobj(response, output, 256 * 1024)
        except (OSError, ValueError, http.client.HTTPException) as error:
            print(f"range {index} attempt {attempt+1}: {error}", flush=True)
            attempt += 1
            time.sleep(min(8, attempt))
    raise RuntimeError(f"range {index} incomplete")


def main(root):
    target = root / "verified-model"
    target.mkdir(exist_ok=True)
    published = target / "pytorch_model.bin"
    if published.exists():
        return
    parts = root / "model-parts"
    parts.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(24) as workers:
        paths = list(workers.map(lambda i: fetch(parts, i), range((SIZE+CHUNK-1)//CHUNK)))
    digest = hashlib.sha256()
    assembled = parts / "assembled.bin"
    with assembled.open("wb") as output:
        for path in paths:
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024**2), b""):
                    output.write(chunk)
                    digest.update(chunk)
    if digest.hexdigest() != DIGEST:
        raise ValueError("weight SHA-256 mismatch")
    for name in CONFIG:
        shutil.copy2(root / "model" / name, target / name)
    os.link(assembled, published)
    print(f"verified {digest.hexdigest()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
