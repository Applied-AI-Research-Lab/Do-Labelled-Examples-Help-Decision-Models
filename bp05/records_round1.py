from __future__ import annotations

import hashlib
import json
import random

import numpy as np

from .config import BUDGETS, DEDUP_COSINE, K_VALUES, RECORDS_DIR, ROUND1_RECORDS_DIR, SEED, TASKS, TASKS_DIR
from .config_round1 import BASE, DRIFT, FIXED, LAT_N, LATENCY, N_FIXED, POOL_DRAWS, RAND_DRAWS, VAL_N
from .records import INSTRUCTIONS, STATE_PREFIX, budget_pool, criteria_for, example_block, unlabelled_block
from .utils import get_logger, read_jsonl, write_jsonl

log = get_logger("records_round1")


def stratified_sample(labels: list[str], n: int, seed: str) -> list[int]:
    by: dict[str, list[int]] = {}
    for i, l in enumerate(labels):
        by.setdefault(l, []).append(i)
    exact = {l: n * len(ix) / len(labels) for l, ix in by.items()}
    take = {l: int(x) for l, x in exact.items()}
    for l in sorted(by, key=lambda l: (-(exact[l] - take[l]), l))[: n - sum(take.values())]:
        take[l] += 1
    rng = random.Random(seed)
    return sorted(i for l in sorted(by) for i in rng.sample(by[l], take[l]))


def build_task(task: str) -> dict[str, int]:
    d = TASKS_DIR / task
    labels = json.loads((d / "labels.json").read_text())
    test, pool = read_jsonl(d / "test.jsonl"), read_jsonl(d / "pool_dedup.jsonl")
    ep = np.load(d / "emb_pool_dedup.npy").astype(np.float32)
    et = np.load(d / "emb_test.npy").astype(np.float32)
    crit = criteria_for(task, labels)
    sims = et @ ep.T

    def rec(item, cond, block, ex, meta):
        return {"id": item["id"], "task": task, "condition": cond, "text": item["text"],
                "state": block + STATE_PREFIX[task] + item["text"], "gold": item["label"],
                "instructions": INSTRUCTIONS[task], "options": labels, "criteria": crit,
                "meta": {**meta, "ex_ids": [e["id"] for e in ex], "ex_labels": [e["label"] for e in ex]}}

    out: dict[str, list] = {c: [] for c in BASE}
    pools = {(b, p): np.array(budget_pool(pool, b, task, p)) for b in BUDGETS for p in POOL_DRAWS[1:]}
    fixed = {}
    for j in range(1, N_FIXED + 1):
        rng = random.Random(f"{SEED}-{task}-fixed{j}")
        fixed[j] = [pool[i] for i in rng.sample(range(len(pool)), 8)]

    for ti, item in enumerate(test):
        for k in K_VALUES:
            for draw in RAND_DRAWS[2:]:
                rng = random.Random(f"{SEED}-{task}-{item['id']}-rand{draw}-k{k}")
                ex = [pool[i] for i in rng.sample(range(len(pool)), k)]
                c = f"k{k}_rand{draw}"
                out[c].append(rec(item, c, example_block(ex), ex, {"k": k, "selection": "random", "draw": draw}))
        for (b, p), idx in pools.items():
            ex = [pool[i] for i in idx[np.argsort(-sims[ti][idx])[:8]][::-1]]
            c = f"k8_knn_b{b}_p{p}"
            out[c].append(rec(item, c, example_block(ex), ex, {"k": 8, "selection": "knn", "budget_per_class": b, "pool_draw": p}))
        for j, ex in fixed.items():
            out[f"k8_fixed{j}"].append(rec(item, f"k8_fixed{j}", example_block(ex), ex, {"k": 8, "selection": "fixed", "draw": j}))
        ex = [pool[i] for i in np.argsort(-sims[ti])[:8][::-1]]
        out["k8_knn_nolab"].append(rec(item, "k8_knn_nolab", unlabelled_block([e["text"] for e in ex]), ex,
                                       {"k": 8, "selection": "knn_unlabelled"}))
        rng = random.Random(f"{SEED}-{task}-{item['id']}-shuf")
        sh = [{**e, "label": rng.choice(labels)} for e in ex]
        out["k8_knn_shuf"].append(rec(item, "k8_knn_shuf", example_block(sh), sh, {"k": 8, "selection": "knn_random_labels"}))

    for vi in stratified_sample([p["label"] for p in pool], VAL_N, f"{SEED}-{task}-val"):
        item = {"id": pool[vi]["id"].replace("-pool-", "-val-"), "text": pool[vi]["text"], "label": pool[vi]["label"]}
        s = ep @ ep[vi]
        blocked = s > DEDUP_COSINE
        blocked[vi] = True
        allowed = [i for i in range(len(pool)) if not blocked[i] and pool[i]["text"] != item["text"]]
        al = np.array(allowed)
        meta = {"pool_id": pool[vi]["id"], "n_excluded": int(len(pool) - len(allowed))}
        out["val_k0"].append(rec(item, "val_k0", "", [], {**meta, "k": 0, "selection": "none"}))
        rng = random.Random(f"{SEED}-{task}-{item['id']}-rand1-k16")
        ex = [pool[i] for i in rng.sample(allowed, 16)]
        out["val_k16_rand1"].append(rec(item, "val_k16_rand1", example_block(ex), ex, {**meta, "k": 16, "selection": "random", "draw": 1}))
        ex = [pool[i] for i in al[np.argsort(-s[al])[:16]][::-1]]
        out["val_k16_knn"].append(rec(item, "val_k16_knn", example_block(ex), ex, {**meta, "k": 16, "selection": "knn"}))

    for c in DRIFT:
        out[c] = [{**r, "condition": c} for r in read_jsonl(RECORDS_DIR / task / f"{c.removeprefix('drift_')}.jsonl")]
    keep = set(random.Random(f"{SEED}-{task}-latency").sample([t["id"] for t in test], min(LAT_N, len(test))))
    for c in LATENCY:
        out[c] = [{**r, "condition": c} for r in read_jsonl(RECORDS_DIR / task / f"{c.removeprefix('lat_')}.jsonl") if r["id"] in keep]
    for c, rows in out.items():
        write_jsonl(ROUND1_RECORDS_DIR / task / f"{c}.jsonl", rows)
    return {c: len(v) for c, v in out.items()}


def check_inputs() -> None:
    from .config import PROJECT_ROOT, results_dir
    man = results_dir("main") / "CODE_MANIFEST.txt"
    bad = n = 0
    for line in man.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64 and parts[1].startswith(("data/tasks/", "data/records/")):
            n += 1
            if hashlib.sha256((PROJECT_ROOT / parts[1]).read_bytes()).hexdigest() != parts[0]:
                bad += 1
                log.error("changed since the main run: %s", parts[1])
    if bad or not n:
        raise SystemExit(f"input check failed ({bad} of {n} files differ)")
    n_main = len(list((results_dir("main") / "raw").glob("*/*/*.jsonl")))
    n_setfit = len(list((results_dir("setfit") / "raw").glob("*/*/*.jsonl")))
    if n_main != 428 or n_setfit != 12:
        raise SystemExit(f"main-run predictions missing: {n_main}/428 in results/main, {n_setfit}/12 in results/setfit")
    log.info("input check: %d files identical to the main run", n)


def main():
    check_inputs()
    manifest = []
    for t in TASKS:
        counts = build_task(t)
        log.info("%s: %d files, %d rows", t, len(counts), sum(counts.values()))
        for c, n in counts.items():
            p = ROUND1_RECORDS_DIR / t / f"{c}.jsonl"
            manifest.append({"task": t, "condition": c, "n": n, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    (ROUND1_RECORDS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log.info("RECORDS-DONE %d files", len(manifest))


if __name__ == "__main__":
    main()
