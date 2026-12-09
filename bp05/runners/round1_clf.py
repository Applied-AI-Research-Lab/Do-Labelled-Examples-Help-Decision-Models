from __future__ import annotations

import argparse
import json

import numpy as np

from ..config import BUDGETS, HF_MODELS, RECORDS_DIR, ROUND1_RECORDS_DIR, SEED, TASKS, TASKS_DIR, raw_path, revision
from ..config_round1 import POOL_DRAWS
from ..records import budget_pool
from ..records_round1 import stratified_sample
from ..utils import append_jsonl, done_ids, get_logger, read_jsonl
from .common import pred_row

log = get_logger("round1_clf")
N_FOLDS = 5


def folds(labels: list[str], task: str) -> np.ndarray:
    fold = np.full(len(labels), -1)
    left = list(range(len(labels)))
    for f in range(N_FOLDS - 1):
        n = round(len(left) / (N_FOLDS - f))
        pick = set(stratified_sample([labels[i] for i in left], n, f"{SEED}-{task}-fold{f}"))
        for j in pick:
            fold[left[j]] = f
        left = [x for j, x in enumerate(left) if j not in pick]
    fold[left] = N_FOLDS - 1
    return fold


def write(out, key, recs, classes, P, meta):
    cl = list(classes)
    rows = [pred_row(r, key, {o: float(p[cl.index(o)]) if o in cl else 0.0 for o in r["options"]}, 0.0, meta=meta)
            for r, p in zip(recs, P)]
    append_jsonl(out, rows)
    log.info("%s: %d rows, accuracy %.4f", out, len(rows), np.mean([a["pred"] == r["gold"] for a, r in zip(rows, recs)]))


def run_embedlr(task, run_name):
    from sklearn.linear_model import LogisticRegression
    d = TASKS_DIR / task
    pool = read_jsonl(d / "pool_dedup.jsonl")
    ep, et = np.load(d / "emb_pool_dedup.npy").astype(np.float32), np.load(d / "emb_test.npy").astype(np.float32)
    y = [p["label"] for p in pool]
    recs = read_jsonl(RECORDS_DIR / task / "k0.jsonl")
    assert [r["id"] for r in recs] == [r["id"] for r in read_jsonl(d / "test.jsonl")]
    lr = lambda ix: LogisticRegression(max_iter=3000, C=10.0, random_state=SEED).fit(ep[ix], [y[i] for i in ix])
    for b in BUDGETS:
        for p in POOL_DRAWS[1:]:
            key = f"embedlr_b{b}_p{p}"
            out = raw_path(run_name, key, task, "k0")
            if done_ids(out):
                continue
            idx = np.array(budget_pool(pool, b, task, p))
            clf = lr(idx)
            write(out, key, recs, clf.classes_, clf.predict_proba(et), {"train_size": len(idx), "pool_draw": p})
    out = raw_path(run_name, "embedlr_oof", task, "val_k0")
    if done_ids(out):
        return
    vrecs = read_jsonl(ROUND1_RECORDS_DIR / task / "val_k0.jsonl")
    pos = {p["id"]: i for i, p in enumerate(pool)}
    vi = np.array([pos[r["meta"]["pool_id"]] for r in vrecs])
    fold = folds(y, task)
    for f in range(N_FOLDS):
        m = fold[vi] == f
        tr = np.where(fold != f)[0]
        clf = lr(tr)
        write(out, "embedlr_oof", [r for r, k in zip(vrecs, m) if k], clf.classes_, clf.predict_proba(ep[vi[m]]),
              {"fold": f, "train_size": int(len(tr))})


def run_modernbert(task, run_name, pilot):
    from .baselines import train_modernbert
    out = raw_path(run_name, "modernbert_oof", task, "val_k0")
    done = done_ids(out)
    pool = read_jsonl(TASKS_DIR / task / "pool_dedup.jsonl")
    vrecs = read_jsonl(ROUND1_RECORDS_DIR / task / "val_k0.jsonl")
    pos = {p["id"]: i for i, p in enumerate(pool)}
    fold = folds([p["label"] for p in pool], task)
    for f in range(1 if pilot else N_FOLDS):
        recs = [r for r in vrecs if fold[pos[r["meta"]["pool_id"]]] == f and r["id"] not in done]
        if not recs:
            continue
        train = [p for i, p in enumerate(pool) if fold[i] != f]
        predict = train_modernbert(task, train[:320] if pilot else train, epochs=1 if pilot else 3, tag=f"fold {f}")
        labels, P = predict([r["text"] for r in recs])
        write(out, "modernbert_oof", recs, labels, P, {"fold": f, "train_size": len(train)})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--which", choices=["embedlr", "modernbert"], required=True)
    ap.add_argument("--run-name", default="round1")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--pilot", action="store_true", help="FOMC only, first fold, 10 training steps")
    a = ap.parse_args()
    tasks = ["fomc"] if a.pilot else (TASKS if a.tasks == "all" else a.tasks.split(","))
    for t in tasks:
        run_embedlr(t, a.run_name) if a.which == "embedlr" else run_modernbert(t, a.run_name, a.pilot)
    log.info("CLF-DONE %s %s", a.which, json.dumps(tasks))


if __name__ == "__main__":
    main()
