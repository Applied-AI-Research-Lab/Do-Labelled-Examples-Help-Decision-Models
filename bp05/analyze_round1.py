from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import beta, norm

from .config import API_PROVIDERS, BUDGETS, GPU_HOUR_USD, K_VALUES, RECORDS_DIR, ROUND1_RECORDS_DIR, TASKS, results_dir
from .config_round1 import BASE, DRIFT, FIXED, LATENCY, POOL_DRAWS, RAND_DRAWS, SYSTEMS, VAL
from .metrics import ece_equal_mass
from .utils import get_logger, latest_ok, read_jsonl

log = get_logger("analyze_round1")
DRIFT_MIN = 0.95
TARGET = 0.02
RUN = "round1"
NB = 10000
_cache: dict = {}
_recs: dict = {}


def records(task, cond):
    if (task, cond) not in _recs:
        p = ROUND1_RECORDS_DIR / task / f"{cond}.jsonl"
        _recs[(task, cond)] = read_jsonl(p if p.exists() else RECORDS_DIR / task / f"{cond}.jsonl")
    return _recs[(task, cond)]


def load(model, task, cond, run=None, rec_cond=None):
    if run is None:
        run = RUN if cond in BASE + DRIFT + LATENCY else "main"
    key = (run, model, task, cond)
    if key not in _cache:
        recs = records(task, rec_cond or cond)
        ok = latest_ok(results_dir(run) / "raw" / model / task / f"{cond}.jsonl")
        if any(r["id"] not in ok for r in recs):
            _cache[key] = None
        else:
            o = recs[0]["options"]
            P = np.array([[ok[r["id"]]["probs"].get(x, 0.0) for x in o] for r in recs], float)
            P /= np.clip(P.sum(1, keepdims=True), 1e-12, None)
            y = np.array([o.index(r["gold"]) for r in recs])
            _cache[key] = {"P": P, "y": y, "pred": P.argmax(1), "c": (P.argmax(1) == y).astype(float), "conf": P.max(1), "o": o,
                           "ids": [r["id"] for r in recs], "tok": np.array([ok[r["id"]]["input_tokens"] or 0 for r in recs], float)}
    return _cache[key]


def boot_mean(d, seed=0):
    rng = np.random.default_rng(seed)
    n = len(d)
    b = np.array([d[rng.integers(0, n, n)].mean() for _ in range(NB)])
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def boot_crossed(D, seed=0):
    rng = np.random.default_rng(seed)
    g, n = D.shape
    wg = rng.multinomial(g, np.ones(g) / g, NB) / g
    wn = rng.multinomial(n, np.ones(n) / n, NB) / n
    b = ((wg @ D) * wn).sum(1)
    return float(D.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def macro_f1(P, y):
    yh, f = P.argmax(1), []
    for k in range(P.shape[1]):
        tp, fp, fn = np.sum((yh == k) & (y == k)), np.sum((yh == k) & (y != k)), np.sum((yh != k) & (y == k))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def cp_upper(k, n, conf=0.95):
    return 1.0 if k >= n else float(beta.ppf(conf, k + 1, n - k))


def cp_interval(k, n):
    if n == 0:
        return np.nan, np.nan
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def threshold(conf, c, rule):
    best, cov = np.inf, 0
    for th in np.unique(conf):
        s = conf >= th
        n, e = int(s.sum()), int((1 - c[s]).sum())
        if (e / n if rule == "point" else cp_upper(e, n)) <= TARGET and n > cov:
            best, cov = th, n
    return best


def rand(m, t, k, d):
    return load(m, t, f"k{k}_rand{d}")


def usable_api():
    rows, ok = [], {m: True for m in SYSTEMS}
    for m in API_PROVIDERS:
        agree, tot = 0, 0
        for t in TASKS:
            for c in DRIFT:
                new, old = load(m, t, c), load(m, t, c.removeprefix("drift_"))
                if new is None or old is None:
                    continue
                agree += int((new["pred"] == old["pred"]).sum())
                tot += len(new["pred"])
                rows.append({"model": m, "task": t, "condition": c, "n": len(new["pred"]), "agreement": float((new["pred"] == old["pred"]).mean()),
                             "acc_main": old["c"].mean(), "acc_again": new["c"].mean(), "mean_abs_dp": float(np.abs(new["P"] - old["P"]).sum(1).mean() / 2)})
        ok[m] = tot > 0 and agree / tot >= DRIFT_MIN
        rows.append({"model": m, "task": "all", "condition": "all", "n": tot, "agreement": agree / tot if tot else np.nan, "usable": ok[m]})
    return pd.DataFrame(rows), ok


def t_systems():
    rows = []
    main = ["k0", "k8_len"] + [f"k{k}_{s}" for k in K_VALUES for s in ("rand1", "rand2", "knn")] + [f"k8_knn_b{b}" for b in BUDGETS]
    for m, t, c in itertools.product(SYSTEMS, TASKS, main + BASE):
        d = load(m, t, c)
        if d is not None:
            rows.append({"model": m, "task": t, "condition": c, "n": len(d["c"]), "accuracy": d["c"].mean(),
                         "macro_f1": macro_f1(d["P"], d["y"]), "ece": ece_equal_mass(d["P"], d["y"]), "tokens": d["tok"].mean()})
    return pd.DataFrame(rows)


def churn(preds):
    v = [float(np.mean(a != b)) for a, b in itertools.combinations(preds, 2)]
    return float(np.mean(v)), min(v), max(v), float(np.mean((np.array(preds) != preds[0]).any(0)))


def t_draws(systems):
    rows = []
    for m, t, k in itertools.product(systems, TASKS, K_VALUES):
        ds, k0 = [rand(m, t, k, d) for d in RAND_DRAWS], load(m, t, "k0")
        if any(d is None for d in ds) or k0 is None:
            continue
        acc = np.array([d["c"].mean() for d in ds])
        C = np.array([d["c"] for d in ds])
        g, lo, hi = boot_crossed(C - k0["c"])
        mean, mn, mx, anyd = churn([d["pred"] for d in ds])
        rows.append({"model": m, "task": t, "k": k, "acc_mean": acc.mean(), "acc_mean_draws12": acc[:2].mean(), "sd": acc.std(ddof=1),
                     "min": acc.min(), "max": acc.max(), "gain": g, "lo": lo, "hi": hi, "churn_mean": mean, "churn_min": mn,
                     "churn_max": mx, "churn_draws12": float(np.mean(ds[0]["pred"] != ds[1]["pred"])), "items_changed_any": anyd,
                     "knn_minus_rand": load(m, t, f"k{k}_knn")["c"].mean() - acc.mean(),
                     **{f"acc_{d}": a for d, a in zip(RAND_DRAWS, acc)}})
    return pd.DataFrame(rows)


def t_fixed(systems):
    rows = []
    for m, t in itertools.product(systems, TASKS):
        ds, k0 = [load(m, t, c) for c in FIXED], load(m, t, "k0")
        if any(d is None for d in ds) or k0 is None:
            continue
        acc = np.array([d["c"].mean() for d in ds])
        g, lo, hi = boot_crossed(np.array([d["c"] for d in ds]) - k0["c"])
        mean, mn, mx, anyd = churn([d["pred"] for d in ds])
        rows.append({"model": m, "task": t, "acc_k0": k0["c"].mean(), "acc_mean": acc.mean(), "sd": acc.std(ddof=1), "min": acc.min(),
                     "max": acc.max(), "gain": g, "lo": lo, "hi": hi, "churn_mean": mean, "churn_min": mn, "churn_max": mx,
                     "items_changed_any": anyd, "acc_knn8": load(m, t, "k8_knn")["c"].mean(), **{f"acc_{i}": a for i, a in enumerate(acc, 1)}})
    return pd.DataFrame(rows)


def pool_systems(m, t, b, p):
    return load(m, t, f"k8_knn_b{b}" if p == 1 else f"k8_knn_b{b}_p{p}")


def pool_clf(kind, t, b, p):
    if p == 1:
        return load(f"{kind}_b{b}", t, "k0", run="main" if kind == "embedlr" else "setfit")
    return load(f"{kind}_b{b}_p{p}", t, "k0", run=RUN)


def t_pools(systems):
    rows, tests = [], []
    for t, b in itertools.product(TASKS, BUDGETS):
        E = [pool_clf("embedlr", t, b, p) for p in POOL_DRAWS]
        S = [pool_clf("setfit", t, b, p) for p in POOL_DRAWS]
        if any(x is None for x in E + S):
            continue
        Ec, Sc = np.array([x["c"] for x in E]), np.array([x["c"] for x in S])
        best = np.where((Sc.mean(1) > Ec.mean(1))[:, None], Sc, Ec)
        for p, e, s in zip(POOL_DRAWS, E, S):
            rows.append({"task": t, "budget": b, "pool": p, "model": "embedlr", "accuracy": e["c"].mean(), "ece": ece_equal_mass(e["P"], e["y"])})
            rows.append({"task": t, "budget": b, "pool": p, "model": "setfit", "accuracy": s["c"].mean(), "ece": ece_equal_mass(s["P"], s["y"])})
        for m in systems:
            D, k0 = [pool_systems(m, t, b, p) for p in POOL_DRAWS], load(m, t, "k0")
            if any(d is None for d in D) or k0 is None:
                continue
            C = np.array([d["c"] for d in D])
            for p, d in zip(POOL_DRAWS, D):
                rows.append({"task": t, "budget": b, "pool": p, "model": m, "accuracy": d["c"].mean(), "ece": ece_equal_mass(d["P"], d["y"])})
            r = {"task": t, "budget": b, "model": m, "acc_k0": k0["c"].mean(), "acc_mean": C.mean(), "acc_sd": C.mean(1).std(ddof=1),
                 "acc_min": C.mean(1).min(), "acc_max": C.mean(1).max(), "best_clf_mean": best.mean(),
                 "best_clf_min": best.mean(1).min(), "best_clf_max": best.mean(1).max(),
                 "pools_above_best": int((C.mean(1) > best.mean(1)).sum())}
            r["d_k0"], r["d_k0_lo"], r["d_k0_hi"] = boot_crossed(C - k0["c"])
            r["d_best"], r["d_best_lo"], r["d_best_hi"] = boot_crossed(C - best)
            r["k0_minus_best"], r["k0_minus_best_lo"], r["k0_minus_best_hi"] = boot_crossed(k0["c"][None] - best)
            r["k0_pools_above_best"] = int((k0["c"].mean() > best.mean(1)).sum())
            tests.append(r)
    return pd.DataFrame(rows), pd.DataFrame(tests)


def t_coverage(systems):
    rows = []
    jobs = [(m, t, c, load(m, t, "val_" + c), load(m, t, c)) for m in systems for t in TASKS for c in ("k0", "k16_rand1", "k16_knn")]
    jobs += [(name, t, "k0", load(oof, t, "val_k0", run=RUN), load(name, t, "k0", run="main"))
             for name, oof in (("embedlr_full", "embedlr_oof"), ("modernbert", "modernbert_oof")) for t in TASKS]
    for m, t, c, v, te in jobs:
        if v is None or te is None:
            continue
        for rule in ("point", "cp95"):
            th = threshold(v["conf"], v["c"], rule)
            sv, s = v["conf"] >= th, te["conf"] >= th
            n, e = int(s.sum()), int((1 - te["c"][s]).sum())
            lo, hi = cp_interval(e, n)
            oracle = threshold(te["conf"], te["c"], rule)
            rows.append({"model": m, "task": t, "condition": c, "rule": rule, "threshold": th, "val_coverage": sv.mean(),
                         "val_error": (1 - v["c"][sv]).mean() if sv.any() else np.nan, "test_coverage": s.mean(), "test_accepted": n,
                         "test_errors": e, "test_error": e / n if n else np.nan, "err_lo": lo, "err_hi": hi,
                         "same_items_coverage": float((te["conf"] >= oracle).mean()), "val_acc": v["c"].mean(), "test_acc": te["c"].mean()})
    return pd.DataFrame(rows)


def vote(recs):
    one, maj = [], []
    for r in recs:
        L = r["meta"]["ex_labels"]
        cn = Counter(L)
        top = max(cn.values())
        one.append(L[-1] == r["gold"])
        maj.append(next(l for l in reversed(L) if cn[l] == top) == r["gold"])
    return float(np.mean(one)), float(np.mean(maj))


def t_split(systems):
    rows = []
    for t in TASKS:
        one, maj = vote(records(t, "val_k16_knn"))
        share = np.mean([np.mean([l == r["gold"] for l in r["meta"]["ex_labels"]]) for r in records(t, "val_k16_knn")])
        for m in systems:
            d = {c: (load(m, t, c), load(m, t, "val_" + c)) for c in ("k0", "k16_rand1", "k16_knn")}
            if any(x is None for pair in d.values() for x in pair):
                continue
            r = {"task": t, "model": m, "val_1nn": one, "val_vote16": maj, "val_label_share16": share}
            for c, (te, v) in d.items():
                r[f"test_{c}"], r[f"val_{c}"] = te["c"].mean(), v["c"].mean()
            for c in ("k16_rand1", "k16_knn"):
                r[f"test_gain_{c}"], r[f"test_gain_{c}_lo"], r[f"test_gain_{c}_hi"] = boot_mean(d[c][0]["c"] - d["k0"][0]["c"])
                r[f"val_gain_{c}"], r[f"val_gain_{c}_lo"], r[f"val_gain_{c}_hi"] = boot_mean(d[c][1]["c"] - d["k0"][1]["c"])
            r["val_ece_k0"], r["val_ece_k16_knn"] = (ece_equal_mass(d[c][1]["P"], d[c][1]["y"]) for c in ("k0", "k16_knn"))
            rows.append(r)
    return pd.DataFrame(rows)


def t_mechanism(systems):
    rows = []
    for m, t in itertools.product(systems, TASKS):
        d = {c: load(m, t, c) for c in ("k0", "k8_knn", "k8_knn_nolab", "k8_knn_shuf")}
        if any(x is None for x in d.values()):
            continue
        r = {"model": m, "task": t, **{f"acc_{c}": x["c"].mean() for c, x in d.items()}}
        for a, b in (("k8_knn", "k0"), ("k8_knn_nolab", "k0"), ("k8_knn_shuf", "k0"), ("k8_knn", "k8_knn_nolab"), ("k8_knn", "k8_knn_shuf")):
            r[f"{a}-{b}"], r[f"{a}-{b}_lo"], r[f"{a}-{b}_hi"] = boot_mean(d[a]["c"] - d[b]["c"])
        sh = records(t, "k8_knn_shuf")
        o = d["k0"]["o"]
        r["shuf_pred_is_a_shown_wrong_label"] = float(np.mean([o[p] in x["meta"]["ex_labels"] and o[p] != x["gold"] and o[q] != o[p]
                                                               for p, q, x in zip(d["k8_knn_shuf"]["pred"], d["k0"]["pred"], sh)]))
        r["nolab_flips_vs_k0"] = float(np.mean(d["k8_knn_nolab"]["pred"] != d["k0"]["pred"]))
        r["shuf_flips_vs_k0"] = float(np.mean(d["k8_knn_shuf"]["pred"] != d["k0"]["pred"]))
        rows.append(r)
    return pd.DataFrame(rows)


def logit_cluster(X, y, groups):
    b = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ b))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]), X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-12:
            break
    p = 1 / (1 + np.exp(-X @ b))
    Hi = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    g = pd.factorize(np.asarray(groups))[0]
    S = np.zeros((g.max() + 1, X.shape[1]))
    np.add.at(S, g, X * (y - p)[:, None])
    G, n, k = len(S), *X.shape
    return b, np.sqrt(np.diag(Hi @ (S.T @ S) @ Hi * (G / (G - 1)) * ((n - 1) / (n - k))))


def t_regression(systems):
    rows = []
    for m, nd in itertools.product(systems, (2, 5)):
        y, lk, kn, tk, it = [], [], [], [], []
        for ti, t in enumerate(TASKS):
            cs = [("k0", 0, 0)] + [(f"k{k}_rand{d}", k, 0) for k in K_VALUES for d in RAND_DRAWS[:nd]] + [(f"k{k}_knn", k, 1) for k in K_VALUES]
            for c, k, s in cs:
                d = load(m, t, c)
                if d is None:
                    y = None
                    break
                y += d["c"].tolist(); lk += [np.log2(k + 1)] * len(d["c"]); kn += [s] * len(d["c"]); tk += [ti] * len(d["c"]); it += d["ids"]
            if y is None:
                break
        if y is None:
            continue
        lk, kn, tk = np.array(lk), np.array(kn), np.array(tk)
        X = np.column_stack([np.ones(len(lk))] + [(tk == i).astype(float) for i in (1, 2, 3)] + [lk, lk * kn])
        b, se = logit_cluster(X, np.array(y), it)
        for j, term in ((4, "lk"), (5, "lk:knn")):
            z = norm.ppf(0.975) * se[j]
            rows.append({"model": m, "draws": nd, "term": term, "coef": b[j], "lo": b[j] - z, "hi": b[j] + z,
                         "p": 2 * norm.sf(abs(b[j] / se[j])), "n": len(lk)})
    return pd.DataFrame(rows)


def t_latency():
    rows = []
    for m, t, c in itertools.product(SYSTEMS, TASKS, LATENCY):
        ok = list(latest_ok(results_dir(RUN) / "raw" / m / t / f"{c}.jsonl").values())[5:]
        if not ok:
            continue
        s = np.array([r["latency_s"] for r in ok])
        tok = float(np.mean([r["input_tokens"] or 0 for r in ok]))
        usd = tok * API_PROVIDERS[m]["usd_per_m_input"] / 1e3 if m in API_PROVIDERS else s.mean() * GPU_HOUR_USD / 3.6
        rows.append({"model": m, "task": t, "condition": c, "n": len(s), "p50_s": np.percentile(s, 50), "p95_s": np.percentile(s, 95),
                     "mean_s": s.mean(), "tokens": tok, "usd_per_1k": usd})
    return pd.DataFrame(rows)


def main():
    global RUN, NB
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="round1")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    RUN, NB = a.run_name, a.n_boot
    out = results_dir(RUN) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    cov = [{"model": m, "task": t, "condition": c, "complete": load(m, t, c) is not None}
           for m in SYSTEMS for t in TASKS for c in BASE + (DRIFT if m in API_PROVIDERS else [])]
    drift, ok = usable_api()
    systems = [m for m in SYSTEMS if ok[m]]
    log.info("systems combined with the main run: %s", systems)
    pd.DataFrame(cov).to_csv(out / "coverage_rows.csv", index=False)
    drift.to_csv(out / "drift.csv", index=False)
    failed = []
    for names, fn in ((["systems"], t_systems), (["draws"], lambda: t_draws(systems)), (["fixed"], lambda: t_fixed(systems)),
                      (["pools", "pools_tests"], lambda: t_pools(systems)), (["coverage"], lambda: t_coverage(systems)),
                      (["split"], lambda: t_split(systems)), (["mechanism"], lambda: t_mechanism(systems)),
                      (["regression"], lambda: t_regression(systems)), (["latency"], t_latency)):
        try:
            res = fn()
        except Exception:
            log.exception("table %s failed", names)
            failed += names
            continue
        for name, df in zip(names, res if isinstance(res, tuple) else (res,)):
            df.to_csv(out / f"{name}.csv", index=False)
            log.info("%-14s %6d rows", name, len(df))
    (out / "summary.json").write_text(json.dumps({"systems": systems, "incomplete": sum(not r["complete"] for r in cov), "n_boot": NB, "failed": failed}))
    log.info("tables written to %s", out)
    if failed:
        raise SystemExit(f"failed tables: {failed}")


if __name__ == "__main__":
    main()
