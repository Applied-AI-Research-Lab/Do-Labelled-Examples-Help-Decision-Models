from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from .config import GPU_HOUR_USD, TASKS, TASKS_DIR, results_dir
from .utils import get_logger, read_jsonl

log = get_logger("latency")


def ms(v):
    return {"p50_ms": float(np.percentile(v, 50) * 1e3), "p95_ms": float(np.percentile(v, 95) * 1e3), "mean_ms": float(np.mean(v) * 1e3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="round1")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--pool-n", type=int, default=None, help="pilot: embed only the first N pool texts")
    a = ap.parse_args()
    import torch

    from .embed import embed_texts, load_model
    rows = []
    for device in ("cuda", "cpu"):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        os.environ["EMBED_DEVICE"] = device
        tok, model, dev = load_model()
        for task in TASKS:
            d = TASKS_DIR / task
            texts = [r["text"] for r in read_jsonl(d / "test.jsonl")][: a.n + 5]
            t = []
            for x in texts:
                t0 = time.perf_counter()
                embed_texts([x], tok, model, dev)
                t.append(time.perf_counter() - t0)
            rows.append({"step": "embed_query", "device": device, "task": task, "n": len(t) - 5, **ms(t[5:])})
            if device == "cuda":
                pool = [r["text"] for r in read_jsonl(d / "pool_dedup.jsonl")][: a.pool_n]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                embed_texts(pool, tok, model, dev)
                s = time.perf_counter() - t0
                rows.append({"step": "embed_pool_once", "device": device, "task": task, "n": len(pool), "seconds": s,
                             "usd": s * GPU_HOUR_USD / 3600})
        del model
        log.info("embedding done on %s (torch threads %d)", device, torch.get_num_threads())
    for task in TASKS:
        d = TASKS_DIR / task
        ep, et = np.load(d / "emb_pool_dedup.npy").astype(np.float32), np.load(d / "emb_test.npy").astype(np.float32)
        t = []
        for q in et[: a.n + 5]:
            t0 = time.perf_counter()
            s = ep @ q
            top = np.argpartition(-s, 16)[:16]
            top[np.argsort(-s[top])]
            t.append(time.perf_counter() - t0)
        rows.append({"step": "search_pool", "device": "cpu", "task": task, "n": len(t) - 5, "pool": len(ep),
                     "index_mb": ep.nbytes / 2 ** 20, **ms(t[5:])})
    out = results_dir(a.run_name) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "retrieval_cost.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
