import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, norm

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
RECM, RECR = ROOT / "data/records", ROOT / "data/records_round1"
TASKD = ROOT / "data/tasks"
TASKS = ["banking77", "bitext", "fomc", "tw_topic"]
TN = {"banking77": "BANKING77", "bitext": "Bitext", "fomc": "FOMC", "tw_topic": "Tw-Topic"}
SYS6 = ["jev", "pplx_api", "pplx", "clef", "qwen_readout", "gemma_readout"]
SYS5 = [m for m in SYS6 if m != "pplx_api"]
SHORT = {"jev": "Jev", "pplx_api": "PD (API)", "pplx": "PD (local)", "clef": "Clef", "qwen_readout": "Qwen3.8",
         "gemma_readout": "Gemma-4"}
NAME = {"jev": "Jev 1.13 (API)", "pplx_api": "PD (API)", "pplx": "PD (local)", "clef": "Clef 27B",
        "qwen_readout": "Qwen3.8 readout", "gemma_readout": "Gemma-4 readout"}
KS = [2, 4, 8, 16]
BUD = [1, 4, 16]
POOLS = [1, 2, 3, 4, 5]
FIXED = [1, 2, 3, 4, 5]
NB = 10000
PRICE = {"jev": 0.042, "pplx_api": 0.02}
GPU_USD = 2.50
R1CONDS = {f"k{k}_rand{d}" for k in KS for d in (3, 4, 5)} | {f"k8_knn_b{b}_p{p}" for b in BUD for p in POOLS[1:]} | \
    {f"k8_fixed{i}" for i in FIXED} | {"k8_knn_nolab", "k8_knn_shuf", "val_k0", "val_k16_rand1", "val_k16_knn",
                                        "drift_k0", "drift_k16_knn", "lat_k0", "lat_k8_knn", "lat_k16_knn"}
F = {}
CHECK = []


def jl(p):
    with open(p) as fh:
        return [json.loads(x) for x in fh if x.strip()]


_rec, _dat = {}, {}


def records(t, c):
    if (t, c) not in _rec:
        p = RECR / t / f"{c}.jsonl"
        _rec[(t, c)] = jl(p if p.exists() else RECM / t / f"{c}.jsonl")
    return _rec[(t, c)]


def load(m, t, c, run=None, rc=None):
    if run is None:
        run = "round1" if c in R1CONDS else ("setfit" if m.startswith("setfit_b") and "_p" not in m else "main")
        if m.startswith(("embedlr_b", "setfit_b")) and "_p" in m:
            run = "round1"
    key = (m, t, c, run)
    if key not in _dat:
        recs = records(t, rc or c)
        ok = {}
        for r in jl(ROOT / "results" / run / "raw" / m / t / f"{c}.jsonl"):
            if not r.get("error"):
                ok[r["id"]] = r
        missing = [r["id"] for r in recs if r["id"] not in ok]
        assert not missing, (m, t, c, run, len(missing))
        o = recs[0]["options"]
        P = np.array([[ok[r["id"]]["probs"].get(x, 0.0) for x in o] for r in recs], float)
        P = P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
        y = np.array([o.index(r["gold"]) for r in recs])
        _dat[key] = {"P": P, "y": y, "pred": P.argmax(1), "c": (P.argmax(1) == y).astype(float), "conf": P.max(1),
                     "ids": [r["id"] for r in recs], "o": o,
                     "tok": np.array([ok[r["id"]].get("input_tokens") or 0 for r in recs], float),
                     "lat": np.array([ok[r["id"]].get("latency_s") or 0 for r in recs], float)}
    return _dat[key]


def draws(m):
    return [1, 2] if m == "pplx_api" else [1, 2, 3, 4, 5]


def rnd(m, t, k):
    return np.array([load(m, t, f"k{k}_rand{d}")["c"] for d in draws(m)])


def pool(m, t, b, p):
    if m.startswith(("embedlr", "setfit")):
        return load(f"{m}_b{b}" + (f"_p{p}" if p > 1 else ""), t, "k0")
    return load(m, t, f"k8_knn_b{b}" if p == 1 else f"k8_knn_b{b}_p{p}")


def boot(d, seed=0):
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


def ece(P, y, nb=15):
    conf, cor = P.max(1), (P.argmax(1) == y).astype(float)
    return float(sum(len(b) / len(conf) * abs(cor[b].mean() - conf[b].mean()) for b in np.array_split(np.argsort(conf), nb) if len(b)))


def cp_upper(k, n):
    return 1.0 if k >= n else float(beta.ppf(0.95, k + 1, n - k))


def threshold(conf, c, rule="point", target=0.02):
    best, cov = np.inf, 0
    for th in np.unique(conf):
        s = conf >= th
        n, e = int(s.sum()), int((1 - c[s]).sum())
        if (e / n if rule == "point" else cp_upper(e, n)) <= target and n > cov:
            best, cov = th, n
    return best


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
    G, (n, k) = len(S), X.shape
    return b, np.sqrt(np.diag(Hi @ (S.T @ S) @ Hi * (G / (G - 1)) * ((n - 1) / (n - k))))


drift = []
for m in ("jev", "pplx_api"):
    ag = tot = 0
    for t in TASKS:
        for c in ("k0", "k16_knn"):
            a, b = load(m, t, "drift_" + c), load(m, t, c)
            assert a["ids"] == b["ids"]
            ag += int((a["pred"] == b["pred"]).sum())
            tot += len(a["pred"])
            drift.append({"model": m, "task": t, "condition": c, "agreement": float((a["pred"] == b["pred"]).mean()),
                          "acc_oct": b["c"].mean(), "acc_nov": a["c"].mean()})
    F[f"drift_{m}"] = ag / tot
drift = pd.DataFrame(drift)
drift.to_csv(OUT / "drift.csv", index=False)
dp = drift[drift.model == "pplx_api"]
F["drift_pplx_api_min"] = dp.agreement.min()
F["drift_pplx_api_min_cells"] = dp[dp.agreement < 0.9][["task", "condition"]].values.tolist()
F["drift_jev_range"] = [drift[drift.model == "jev"].agreement.min(), drift[drift.model == "jev"].agreement.max()]
F["drift_pplx_api_b77_k0_acc"] = dp[(dp.task == "banking77") & (dp.condition == "k0")][["acc_oct", "acc_nov"]].values.tolist()[0]

acc = []
for t in TASKS:
    for m in SYS6:
        k0 = load(m, t, "k0")["c"]
        r = {"task": t, "model": m, "k0": k0.mean(), "n_draws": len(draws(m))}
        for k in KS:
            R = rnd(m, t, k)
            r[f"rand{k}"] = R.mean()
            r[f"rand{k}_sd"] = R.mean(1).std(ddof=1)
            r[f"rand{k}_draws12"] = R[:2].mean()
            r[f"knn{k}"] = load(m, t, f"k{k}_knn")["c"].mean()
        r["d_knn16"], r["d_knn16_lo"], r["d_knn16_hi"] = boot(load(m, t, "k16_knn")["c"] - k0)
        r["d_knn2"] = r["knn2"] - r["k0"]
        r["d_rand16"], r["d_rand16_lo"], r["d_rand16_hi"] = boot(rnd(m, t, 16).mean(0) - k0)
        acc.append(r)
acc = pd.DataFrame(acc)
acc.to_csv(OUT / "accuracy.csv", index=False)
a = acc.set_index(["task", "model"])
F["rand16_range"] = [acc.d_rand16.min(), acc.d_rand16.max()]
for t in TASKS:
    s = acc[acc.task == t]
    F[f"rand16_{t}"] = {"min": s.d_rand16.min(), "max": s.d_rand16.max(), "sig_pos": s[s.d_rand16_lo > 0].model.tolist(),
                        "sig_neg": s[s.d_rand16_hi < 0].model.tolist(), "mean6": s.d_rand16.mean(), "knn_mean6": s.d_knn16.mean()}
F["rand_mean_5vs2_maxdiff"] = max(abs(acc[f"rand{k}"] - acc[f"rand{k}_draws12"]).max() for k in KS)
F["rand_draw_sd_max_sys5"] = max(acc[acc.model != "pplx_api"][f"rand{k}_sd"].max() for k in KS)

reg = []
for m in SYS6:
    y, lk, kn, tk, it = [], [], [], [], []
    for ti, t in enumerate(TASKS):
        cs = [("k0", 0, 0)] + [(f"k{k}_rand{d}", k, 0) for k in KS for d in draws(m)] + [(f"k{k}_knn", k, 1) for k in KS]
        for c, k, s in cs:
            d = load(m, t, c)
            y += d["c"].tolist(); lk += [np.log2(k + 1)] * 400; kn += [s] * 400; tk += [ti] * 400; it += d["ids"]
    lk, kn, tk = np.array(lk), np.array(kn), np.array(tk)
    X = np.column_stack([np.ones(len(lk))] + [(tk == i).astype(float) for i in (1, 2, 3)] + [lk, lk * kn])
    b, se = logit_cluster(X, np.array(y, float), it)
    for j, term in ((4, "lk"), (5, "lk:knn")):
        z = norm.ppf(0.975) * se[j]
        reg.append({"model": m, "term": term, "coef": b[j], "lo": b[j] - z, "hi": b[j] + z, "p": 2 * norm.sf(abs(b[j] / se[j])), "n": len(lk)})
reg = pd.DataFrame(reg)
reg.to_csv(OUT / "regression.csv", index=False)
sv = pd.read_csv(ROOT / "results/round1/tables/regression.csv")
x = reg.merge(sv[sv.draws == 5], on=["model", "term"])
x = x[x.model != "pplx_api"]
CHECK.append(("regression 5 draws vs server", float(np.abs(x.coef_x - x.coef_y).max())))
rg = reg.set_index(["model", "term"])
F["reg"] = {m: {"b1": rg.loc[(m, "lk")].coef, "p1": rg.loc[(m, "lk")].p, "b2": rg.loc[(m, "lk:knn")].coef} for m in SYS6}

LABEL_LINE = re.compile(r"\n(\d+)\. ")


def shown_labels(r):
    if "ex_labels" in (r.get("meta") or {}):
        return r["meta"]["ex_labels"]
    blk = r["state"].split("\n\nItem to decide:\n")[0]
    if not blk.startswith("Labelled examples:"):
        return []
    k = r["meta"]["k"] if r["meta"].get("budget_per_class") != 1 or r["task"] != "fomc" else 3
    pos, st = [], 0
    for i in range(1, k + 1):
        j = blk.find(f"\n{i}. ", st)
        assert j >= 0
        pos.append(j)
        st = j + 1
    return [blk[pos[i]:(pos[i + 1] if i + 1 < k else len(blk))].rsplit(" -> ", 1)[1].strip() for i in range(k)]


def vote_stats(recs):
    one, vote, vconf, share = [], [], [], []
    for r in recs:
        L = shown_labels(r)
        cn = Counter(L)
        top = max(cn.values())
        one.append(L[-1] == r["gold"])
        vote.append(next(l for l in reversed(L) if cn[l] == top) == r["gold"])
        vconf.append(top / len(L))
        share.append(np.mean([l == r["gold"] for l in L]))
    return np.array(one, float), np.array(vote, float), np.array(vconf), float(np.mean(share))


share = {}
for t in TASKS:
    share[(t, "k8_knn")] = vote_stats(records(t, "k8_knn"))[3]
    share[(t, "k8_rand")] = np.mean([vote_stats(records(t, f"k8_rand{d}"))[3] for d in range(1, 6)])
    for k in KS:
        share[(t, f"k{k}_knn")] = vote_stats(records(t, f"k{k}_knn"))[3]
        share[(t, f"k{k}_rand")] = np.mean([vote_stats(records(t, f"k{k}_rand{d}"))[3] for d in range(1, 6)])
    for b in BUD:
        share[(t, f"b{b}")] = np.mean([vote_stats(records(t, f"k8_knn_b{b}" + (f"_p{p}" if p > 1 else "")))[3] for p in POOLS])
    share[(t, "shuf")] = vote_stats(records(t, "k8_knn_shuf"))[3]
F["share"] = {f"{t}|{c}": v for (t, c), v in share.items()}

vote_cov = {}
for t in TASKS:
    _, vv, vcv, _ = vote_stats(records(t, "val_k16_knn"))
    _, vt, vct, _ = vote_stats(records(t, "k16_knn"))
    th = threshold(vcv, vv)
    s = vct >= th
    vote_cov[t] = (s.mean(), float((1 - vt[s]).mean()) if s.any() else np.nan)
F["vote16_cov_val"] = {t: list(v) for t, v in vote_cov.items()}

KN = [("k2_knn", "2 retrieved, all labels", None), ("k8_knn", "8 retrieved, all labels", None), ("k16_knn", "16 retrieved, all labels", None),
      ("b1", "8 retrieved, 1 per class", 1), ("b4", "8 retrieved, 4 per class", 4), ("b16", "8 retrieved, 16 per class", 16)]
knn_rows = []
for t in TASKS:
    for c, lab, b in KN:
        if b is None:
            one, vote, _, sh = vote_stats(records(t, c))
            sysacc = {m: load(m, t, c)["c"].mean() for m in SYS6}
            nab = sum(boot(load(m, t, c)["c"] - vote)[1] > 0 for m in SYS6)
            nbe = sum(boot(load(m, t, c)["c"] - vote)[2] < 0 for m in SYS6)
            nsys = 6
            o1, ov = one.mean(), vote.mean()
        else:
            st = [vote_stats(records(t, f"k8_knn_b{b}" + (f"_p{p}" if p > 1 else ""))) for p in POOLS]
            V = np.array([s_[1] for s_ in st])
            o1, ov, sh = np.mean([s_[0].mean() for s_ in st]), V.mean(), np.mean([s_[3] for s_ in st])
            sysacc = {m: np.mean([pool(m, t, b, p)["c"].mean() for p in POOLS]) for m in SYS5}
            nab = nbe = 0
            for m in SYS5:
                D = np.array([pool(m, t, b, p)["c"] for p in POOLS]) - V
                _, lo, hi = boot_crossed(D)
                nab += lo > 0
                nbe += hi < 0
            nsys = 5
        knn_rows.append({"task": t, "cond": c, "share": sh, "one_nn": o1, "vote": ov, "sys_min": min(sysacc.values()),
                         "sys_max": max(sysacc.values()), "above": int(nab), "below": int(nbe), "n_sys": nsys})
knn = pd.DataFrame(knn_rows)
knn.to_csv(OUT / "knn.csv", index=False)
F["knn_below_any"] = int(knn.below.sum())
cs_ = knn[knn.task.isin(["banking77", "bitext"]) & knn.cond.isin(["k2_knn", "k8_knn", "k16_knn"])]
F["knn_cs_sig"] = int(cs_.above.sum())
fin = knn[knn.task.isin(["fomc", "tw_topic"]) & knn.cond.isin(["k2_knn", "k8_knn", "k16_knn"])]
F["knn_fin_gap"] = [float((fin.sys_min - fin.vote).min()), float((fin.sys_max - fin.vote).max())]
bd = knn[knn.cond.str.startswith("b")]
F["knn_budget_gap"] = [float((bd.sys_min - bd.vote).min()), float((bd.sys_max - bd.vote).max())]
F["knn_budget_all_sig"] = bool((bd.above == bd.n_sys).all())

mainT = pd.read_csv(ROOT / "results/main/tables/main.csv").set_index(["model", "task", "condition"])
sysT = pd.read_csv(ROOT / "results/round1/tables/systems.csv").set_index(["model", "task", "condition"])
dip = pd.read_csv(ROOT / "results/main/tables/dip.csv").set_index(["model", "task", "condition"])


def ece_of(m, t, c):
    return mainT.loc[(m, t, c), "ece"] if (m, t, c) in mainT.index else sysT.loc[(m, t, c), "ece"]


mx = 0
for (m, t, c), r in sysT.iterrows():
    if c in R1CONDS and m in SYS5 and not c.startswith("val_"):
        d = load(m, t, c)
        mx = max(mx, abs(ece(d["P"], d["y"]) - r.ece) if m != "jev" else 0)
CHECK.append(("ECE round1 conditions vs server (non-Jev)", mx))

lenT = pd.read_csv(ROOT / "results/main/tables/length.csv").set_index(["model", "task", "comparison"])
mech = []
for m in SYS6:
    for t in TASKS:
        r = lenT.loc[(m, t, "k8_len - k0")]
        row = {"model": m, "task": t, "len": r.acc_diff, "len_lo": r.lo, "len_hi": r.hi}
        if m in SYS5:
            k0 = load(m, t, "k0")["c"]
            for c in ("k8_knn_nolab", "k8_knn_shuf", "k8_knn"):
                row[c], row[c + "_lo"], row[c + "_hi"] = boot(load(m, t, c)["c"] - k0)
            row["knn_minus_nolab"] = row["k8_knn"] - row["k8_knn_nolab"]
            row["flip_shuf"] = float(np.mean(load(m, t, "k8_knn_shuf")["pred"] != load(m, t, "k0")["pred"]))
            sh, d, d0 = records(t, "k8_knn_shuf"), load(m, t, "k8_knn_shuf"), load(m, t, "k0")
            o = d["o"]
            row["follow_wrong"] = float(np.mean([o[p] in x["meta"]["ex_labels"] and o[p] != x["gold"] and p != p0
                                                 for p, p0, x in zip(d["pred"], d0["pred"], sh)]))
        mech.append(row)
mech = pd.DataFrame(mech)
mech.to_csv(OUT / "controls.csv", index=False)
sv = pd.read_csv(ROOT / "results/round1/tables/mechanism.csv")
x = mech.dropna(subset=["k8_knn_nolab"]).merge(sv, on=["model", "task"])
CHECK.append(("mechanism nolab-k0 vs server", float(np.abs(x.k8_knn_nolab - x["k8_knn_nolab-k0"]).max())))


m5 = mech.dropna(subset=["k8_knn_nolab"])
F["ctrl_len_sig"] = mech[(mech.len_lo > 0) | (mech.len_hi < 0)][["model", "task", "len"]].values.tolist()
F["ctrl_nolab_range"] = [m5.k8_knn_nolab.min(), m5.k8_knn_nolab.max()]
F["ctrl_nolab_sig"] = m5[(m5.k8_knn_nolab_lo > 0) | (m5.k8_knn_nolab_hi < 0)][["model", "task", "k8_knn_nolab"]].values.tolist()
F["ctrl_shuf_by_task"] = {t: [m5[m5.task == t].k8_knn_shuf.min(), m5[m5.task == t].k8_knn_shuf.max()] for t in TASKS}
F["ctrl_knn_minus_nolab_by_task"] = {t: [m5[m5.task == t].knn_minus_nolab.min(), m5[m5.task == t].knn_minus_nolab.max()] for t in TASKS}
F["ctrl_follow_wrong_by_task"] = {t: [m5[m5.task == t].follow_wrong.min(), m5[m5.task == t].follow_wrong.max()] for t in TASKS}
F["ctrl_shuf_sig_neg"] = int(((m5.k8_knn_shuf_hi < 0)).sum())

cov = []


def cov_row(name, t, c, v, te, extra=None):
    out = {"model": name, "task": t, "condition": c, **(extra or {})}
    for rule in ("point", "cp95"):
        th = threshold(v["conf"], v["c"], rule)
        s = te["conf"] >= th
        n, e = int(s.sum()), int((1 - te["c"][s]).sum())
        out[f"{rule}_cov"], out[f"{rule}_n"], out[f"{rule}_err"] = s.mean(), n, (e / n if n else np.nan)
        out[f"{rule}_val_cov"] = float((v["conf"] >= th).mean())
    out["insample_cov"] = float((te["conf"] >= threshold(te["conf"], te["c"])).mean())
    cov.append(out)


for m in SYS6:
    for t in TASKS:
        for c in ("k0", "k16_rand1", "k16_knn"):
            v = load(m, t, "val_" + c)
            if m == "pplx_api":
                if c == "k16_rand1":
                    continue
                cov_row(m, t, c, v, load(m, t, "drift_" + c), {"test_period": "november"})
            else:
                cov_row(m, t, c, v, load(m, t, c))
for name, oof in (("embedlr_full", "embedlr_oof"), ("modernbert", "modernbert_oof")):
    for t in TASKS:
        cov_row(name, t, "k0", load(oof, t, "val_k0", run="round1"), load(name, t, "k0", run="main"))
cov = pd.DataFrame(cov)
cov.to_csv(OUT / "coverage.csv", index=False)
sv = pd.read_csv(ROOT / "results/round1/tables/coverage.csv")
x = cov[cov.model != "pplx_api"].merge(sv[sv.rule == "point"], on=["model", "task", "condition"])
CHECK.append(("coverage (point rule) vs server", float(np.abs(x.point_cov - x.test_coverage).max())))
cv = cov.set_index(["model", "task", "condition"])


kc = cov[(cov.condition == "k16_knn") & cov.model.isin(SYS6)]
F["cov_tw_k0_max"] = float(cov[(cov.task == "tw_topic") & (cov.condition == "k0") & cov.model.isin(SYS6)].point_cov.max())
tw = kc[(kc.task == "tw_topic") & (kc.point_n > 0)]
F["cov_tw_k16"] = {r.model: [r.point_cov, r.point_err] for r in tw.itertuples()}
F["cov_tw_k16_cp95"] = {r.model: [r.cp95_cov, r.cp95_err] for r in kc[kc.task == "tw_topic"].itertuples()}
b77 = kc[(kc.task == "banking77")]
F["cov_b77_k16"] = {r.model: [r.point_cov, r.point_err] for r in b77.itertuples()}
F["cov_b77_k0"] = {r.model: [r.point_cov, r.point_err] for r in cov[(cov.task == "banking77") & (cov.condition == "k0") & cov.model.isin(SYS6)].itertuples()}
F["cov_fomc_max"] = float(cov[(cov.task == "fomc") & cov.model.isin(SYS6)].point_cov.max())
sel = cov[cov.point_n >= 50]
F["cov_err_range_n50"] = [float(sel.point_err.min()), float(sel.point_err.max())]
F["cov_err_over3_n50"] = sel[sel.point_err > 0.03][["model", "task", "condition", "point_cov", "point_err", "point_n"]].values.tolist()
sel2 = cov[cov.cp95_n >= 50]
F["cov_cp95_err_max_n50"] = float(sel2.cp95_err.max())
F["cov_cp95_err_over2"] = sel2[sel2.cp95_err > 0.02][["model", "task", "condition", "cp95_err", "cp95_n"]].values.tolist()
F["cov_insample_vs_val"] = cov[cov.model.isin(SYS5) & (cov.condition == "k16_knn")][["model", "task", "insample_cov", "point_cov", "point_err"]].values.tolist()
pp = []
for t in TASKS:
    for c in ("k0", "k16_knn"):
        v, te = load("pplx_api", t, "val_" + c), load("pplx_api", t, c)
        th = threshold(v["conf"], v["c"])
        s = te["conf"] >= th
        pp.append([t, c, float(s.mean()), float((1 - te["c"][s]).mean()) if s.any() else None])
F["pplx_api_nov_threshold_on_oct"] = pp

var = []
for m in SYS5:
    for t in TASKS:
        R = [load(m, t, f"k8_rand{d}") for d in range(1, 6)]
        Fx = [load(m, t, f"k8_fixed{i}") for i in FIXED]
        k0 = load(m, t, "k0")
        pairs = [float(np.mean(R[i]["pred"] != R[j]["pred"])) for i in range(5) for j in range(i + 1, 5)]
        P_ = np.array([r_["pred"] for r_ in R])
        changed = (P_ != P_[0]).any(0)
        conf = np.mean([r_["conf"] for r_ in R], 0)
        accs = [r_["c"].mean() for r_ in R]
        facc = [x_["c"].mean() for x_ in Fx]
        gF, gFlo, gFhi = boot_crossed(np.array([x_["c"] for x_ in Fx]) - k0["c"])
        fpairs = [float(np.mean(Fx[i]["pred"] != Fx[j]["pred"])) for i in range(5) for j in range(i + 1, 5)]
        allk = {k: [load(m, t, f"k{k}_rand{d}")["c"].mean() for d in range(1, 6)] for k in KS}
        var.append({"model": m, "task": t, "rand_min": min(accs), "rand_max": max(accs), "rand_spread": max(accs) - min(accs),
                    "fixed_min": min(facc), "fixed_max": max(facc), "fixed_spread": max(facc) - min(facc), "fixed_mean": np.mean(facc),
                    "fixed_gain": gF, "fixed_gain_lo": gFlo, "fixed_gain_hi": gFhi, "k0": k0["c"].mean(),
                    "knn8": load(m, t, "k8_knn")["c"].mean(), "churn_mean": np.mean(pairs), "churn_max": max(pairs),
                    "fixed_churn_mean": np.mean(fpairs), "changed_any": changed.mean(),
                    "conf_changed": float(conf[changed].mean()), "conf_stable": float(conf[~changed].mean()),
                    "max_spread_any_k": max(max(v) - min(v) for v in allk.values()),
                    "len_churn": float(np.mean(load(m, t, "k8_len")["pred"] != k0["pred"]))})
var = pd.DataFrame(var)
var.to_csv(OUT / "variation.csv", index=False)
F["var"] = {"rand_spread_max": var.rand_spread.max(), "fixed_spread_max": var.fixed_spread.max(),
            "fixed_spread_argmax": var.loc[var.fixed_spread.idxmax(), ["model", "task", "fixed_min", "fixed_max"]].tolist(),
            "churn_range": [var.churn_mean.min(), var.churn_mean.max()], "changed_any_range": [var.changed_any.min(), var.changed_any.max()],
            "churn_by_task": var.groupby("task").churn_mean.mean().to_dict(),
            "conf_changed_range": [var.conf_changed.min(), var.conf_changed.max()], "conf_stable_range": [var.conf_stable.min(), var.conf_stable.max()],
            "conf_changed_lower_all": bool((var.conf_changed < var.conf_stable).all()),
            "max_spread_any_k": var.max_spread_any_k.max(), "len_churn_range": [var.len_churn.min(), var.len_churn.max()],
            "fixed_sig_pos": var[var.fixed_gain_lo > 0][["model", "task", "fixed_gain"]].values.tolist(),
            "fixed_sig_neg": var[var.fixed_gain_hi < 0][["model", "task", "fixed_gain"]].values.tolist(),
            "fixed_gain_range": [var.fixed_gain.min(), var.fixed_gain.max()],
            "fixed_max_vs_knn8_min_gap": float((var.knn8 - var.fixed_max).min())}
sv = pd.read_csv(ROOT / "results/round1/tables/draws.csv")
x = var.merge(sv[sv.k == 8], on=["model", "task"])
CHECK.append(("churn mean (5 draws) vs server", float(np.abs(x.churn_mean_x - x.churn_mean_y).max())))
F["len_churn6"] = [min(float(np.mean(load(m, t, "k8_len")["pred"] != load(m, t, "k0")["pred"])) for m in SYS6 for t in TASKS),
                   max(float(np.mean(load(m, t, "k8_len")["pred"] != load(m, t, "k0")["pred"])) for m in SYS6 for t in TASKS)]

NPOOL = {"banking77": {1: 77, 4: 308, 16: 1232}, "bitext": {1: 27, 4: 108, 16: 432}, "fomc": {1: 3, 4: 12, 16: 48},
         "tw_topic": {1: 20, 4: 80, 16: 320}}
bud = []
for t in TASKS:
    k0s = {m: load(m, t, "k0")["c"] for m in SYS5}
    for b in BUD:
        E = np.array([pool("embedlr", t, b, p)["c"] for p in POOLS])
        S = np.array([pool("setfit", t, b, p)["c"] for p in POOLS])
        best = np.where((S.mean(1) > E.mean(1))[:, None], S, E)
        r = {"task": t, "b": b, "labels": NPOOL[t][b], "lin": E.mean(), "lin_min": E.mean(1).min(), "lin_max": E.mean(1).max(),
             "sf": S.mean(), "sf_min": S.mean(1).min(), "sf_max": S.mean(1).max(), "best": best.mean(),
             "lin_ece": np.mean([ece(pool("embedlr", t, b, p)["P"], pool("embedlr", t, b, p)["y"]) for p in POOLS]),
             "sf_ece": np.mean([ece(pool("setfit", t, b, p)["P"], pool("setfit", t, b, p)["y"]) for p in POOLS])}
        pm, sds, eces, above0, aboveC, belowC, k0_aboveC = {}, [], [], 0, 0, 0, 0
        for m in SYS5:
            C = np.array([pool(m, t, b, p)["c"] for p in POOLS])
            pm[m] = C.mean()
            sds.append(C.mean(1).std(ddof=1))
            eces.append(np.mean([ece(pool(m, t, b, p)["P"], pool(m, t, b, p)["y"]) for p in POOLS]))
            above0 += boot_crossed(C - k0s[m])[1] > 0
            _, lo, hi = boot_crossed(C - best)
            aboveC += lo > 0
            belowC += hi < 0
            k0_aboveC += boot_crossed(k0s[m][None] - best)[1] > 0
        r.update({"pm_min": min(pm.values()), "pm_max": max(pm.values()), "pm_best": max(pm, key=pm.get), "pool_sd_mean": np.mean(sds),
                  "pool_sd_max": max(sds), "above_k0": int(above0), "above_clf": int(aboveC), "below_clf": int(belowC),
                  "k0_above_clf": int(k0_aboveC), "prompt_ece_min": min(eces), "prompt_ece_max": max(eces),
                  "gain_min": min(pm[m] - k0s[m].mean() for m in SYS5), "gain_max": max(pm[m] - k0s[m].mean() for m in SYS5)})
        bud.append(r)
    clf = load("embedlr_full", t, "k0", run="main")["c"]
    pm = {m: load(m, t, "k8_knn")["c"].mean() for m in SYS5}
    bud.append({"task": t, "b": "all", "labels": sum(1 for _ in open(TASKD / t / "pool_dedup.jsonl")), "lin": clf.mean(),
                "pm_min": min(pm.values()), "pm_max": max(pm.values()), "pm_best": max(pm, key=pm.get),
                "above_k0": int(sum(boot(load(m, t, "k8_knn")["c"] - k0s[m])[1] > 0 for m in SYS5)),
                "above_clf": int(sum(boot(load(m, t, "k8_knn")["c"] - clf)[1] > 0 for m in SYS5)),
                "below_clf": int(sum(boot(load(m, t, "k8_knn")["c"] - clf)[2] < 0 for m in SYS5)),
                "mb": load("modernbert", t, "k0", run="main")["c"].mean(),
                "gain_min": min(pm[m] - k0s[m].mean() for m in SYS5), "gain_max": max(pm[m] - k0s[m].mean() for m in SYS5)})
bud = pd.DataFrame(bud)
bud.to_csv(OUT / "budget.csv", index=False)
sv = pd.read_csv(ROOT / "results/round1/tables/pools_tests.csv")
chk = []
for r in bud[bud.b != "all"].itertuples():
    s_ = sv[(sv.task == r.task) & (sv.budget == r.b) & sv.model.isin(SYS5)]
    chk.append(abs(s_.best_clf_mean.iloc[0] - r.best))
    chk.append(abs(int((s_.d_best_lo > 0).sum()) - r.above_clf))
CHECK.append(("budget: better-classifier mean and count above vs server", float(max(chk))))
k0range = {t: [min(load(m, t, "k0")["c"].mean() for m in SYS5), max(load(m, t, "k0")["c"].mean() for m in SYS5)] for t in TASKS}
bb = bud[bud.b != "all"]
F["budget"] = {"b14_above_clf_all": bool((bb[bb.b.isin([1, 4])].above_clf == 5).all()),
               "b14_n": int(bb[bb.b.isin([1, 4])].above_clf.sum()),
               "b16_above": {r.task: r.above_clf for r in bb[bb.b == 16].itertuples()},
               "b16_below": {r.task: r.below_clf for r in bb[bb.b == 16].itertuples()},
               "pool_sd_max_prompted": float(bb.pool_sd_max.max()),
               "pool_range_lin": {f"{r.task}|{r.b}": [r.lin_min, r.lin_max] for r in bb.itertuples()},
               "pool_range_sf": {f"{r.task}|{r.b}": [r.sf_min, r.sf_max] for r in bb.itertuples()},
               "lin_spread_max": float((bb.lin_max - bb.lin_min).max()), "sf_spread_max": float((bb.sf_max - bb.sf_min).max()),
               "gain_vs_k0": {f"{r.task}|{r.b}": [r.gain_min, r.gain_max, r.above_k0] for r in bud.itertuples()},
               "k0_above_clf": {f"{r.task}|{r.b}": r.k0_above_clf for r in bb.itertuples()},
               "lin_ece_cs": [float(bb[bb.task.isin(['banking77', 'bitext'])].lin_ece.min()), float(bb[bb.task.isin(['banking77', 'bitext'])].lin_ece.max())],
               "prompt_ece_cs": [float(bb[bb.task.isin(['banking77', 'bitext'])].prompt_ece_min.min()), float(bb[bb.task.isin(['banking77', 'bitext'])].prompt_ece_max.max())],
               "lin_ece_fomc": [float(bb[bb.task == 'fomc'].lin_ece.min()), float(bb[bb.task == 'fomc'].lin_ece.max())],
               "prompt_ece_fomc": [float(bb[bb.task == 'fomc'].prompt_ece_min.min()), float(bb[bb.task == 'fomc'].prompt_ece_max.max())],
               "sf_b16": {r.task: r.sf for r in bb[bb.b == 16].itertuples()}, "lin_b16": {r.task: r.lin for r in bb[bb.b == 16].itertuples()},
               "pm_b16": {r.task: [r.pm_min, r.pm_max] for r in bb[bb.b == 16].itertuples()},
               "sf_vs_lin": {f"{r.task}|{r.b}": [r.sf, r.lin] for r in bb.itertuples()}}

split = []
for m in SYS5:
    for t in TASKS:
        r = {"model": m, "task": t}
        for c in ("k0", "k16_rand1", "k16_knn"):
            r[f"test_{c}"], r[f"val_{c}"] = load(m, t, c)["c"].mean(), load(m, t, "val_" + c)["c"].mean()
        for c in ("k16_rand1", "k16_knn"):
            r[f"val_gain_{c}"], r[f"val_gain_{c}_lo"], r[f"val_gain_{c}_hi"] = boot(load(m, t, "val_" + c)["c"] - load(m, t, "val_k0")["c"])
            r[f"test_gain_{c}"] = r[f"test_{c}"] - r["test_k0"]
        split.append(r)
split = pd.DataFrame(split)
split.to_csv(OUT / "split.csv", index=False)
F["split"] = {t: {"val_knn_gain": [split[split.task == t].val_gain_k16_knn.min(), split[split.task == t].val_gain_k16_knn.max()],
                  "test_knn_gain": [split[split.task == t].test_gain_k16_knn.min(), split[split.task == t].test_gain_k16_knn.max()],
                  "val_rand_gain": [split[split.task == t].val_gain_k16_rand1.min(), split[split.task == t].val_gain_k16_rand1.max()],
                  "k0_diff": [float((split[split.task == t].val_k0 - split[split.task == t].test_k0).min()), float((split[split.task == t].val_k0 - split[split.task == t].test_k0).max())],
                  "knn_diff": [float((split[split.task == t].val_k16_knn - split[split.task == t].test_k16_knn).min()), float((split[split.task == t].val_k16_knn - split[split.task == t].test_k16_knn).max())],
                  "val_knn_sig": int((split[split.task == t].val_gain_k16_knn_lo > 0).sum())} for t in TASKS}
F["split_vote"] = {t: list(vote_stats(records(t, "val_k16_knn"))[1:2][0].mean() for _ in [0]) + [vote_stats(records(t, "k16_knn"))[1].mean()] for t in TASKS}
F["split_share16"] = {t: [vote_stats(records(t, "val_k16_knn"))[3], vote_stats(records(t, "k16_knn"))[3]] for t in TASKS}

lat = []
for m in SYS6:
    for t in TASKS:
        for c in ("k0", "k8_knn", "k16_knn"):
            rows_ = jl(ROOT / "results/round1/raw" / m / t / f"lat_{c}.jsonl")
            s = np.array([r_["latency_s"] for r_ in rows_ if not r_.get("error")][5:])
            lat.append({"model": m, "task": t, "condition": c, "p50": np.percentile(s, 50), "p95": np.percentile(s, 95)})
lat = pd.DataFrame(lat)
lat.to_csv(OUT / "latency.csv", index=False)
cost = []
for m in SYS6:
    for c in ("k0", "k8_knn", "k16_knn"):
        tok = np.mean([load(m, t, c)["tok"].mean() for t in TASKS])
        usd = np.mean([load(m, t, c)["tok"].mean() * PRICE[m] / 1e6 * 1000 if m in PRICE else load(m, t, c)["lat"].mean() * GPU_USD / 3600 * 1000 for t in TASKS])
        L_ = lat[(lat.model == m) & (lat.condition == c)]
        cost.append({"model": m, "condition": c, "tokens": tok, "usd": usd, "p50_mean": L_.p50.mean(), "p50_min": L_.p50.min(), "p50_max": L_.p50.max(),
                     "p95_max": L_.p95.max()})
cost = pd.DataFrame(cost)
cost.to_csv(OUT / "cost.csv", index=False)
rc = pd.read_csv(ROOT / "results/round1/tables/retrieval_cost.csv")
emb_q = rc[(rc.step == "embed_query") & (rc.device == "cuda")]
emb_qc = rc[(rc.step == "embed_query") & (rc.device == "cpu")]
pool_e = rc[rc.step == "embed_pool_once"]
srch = rc[rc.step == "search_pool"]
per_item_batch = float((pool_e.seconds / pool_e.n).mean())
F["retrieval"] = {"query_gpu_p50_ms": [emb_q.p50_ms.min(), emb_q.p50_ms.max()], "query_cpu_p50_ms": [emb_qc.p50_ms.min(), emb_qc.p50_ms.max()],
                  "search_p50_ms": [srch.p50_ms.min(), srch.p50_ms.max()], "index_mb": [srch.index_mb.min(), srch.index_mb.max()],
                  "pool_embed_s": [pool_e.seconds.min(), pool_e.seconds.max()], "pool_embed_usd_max": float(pool_e.usd.max()),
                  "usd_per_1k_batch": per_item_batch * GPU_USD / 3600 * 1000,
                  "usd_per_1k_single_gpu": float(emb_q.mean_ms.mean() / 1000 * GPU_USD / 3600 * 1000)}
cs = cost.set_index(["model", "condition"])
F["latency"] = {m: {c: [cs.loc[(m, c), "p50_min"], cs.loc[(m, c), "p50_max"]] for c in ("k0", "k16_knn")} for m in SYS6}
F["cost16"] = {m: cs.loc[(m, "k16_knn"), "usd"] for m in SYS6}

dec = {}
for m in SYS6:
    n = 0
    for p in (ROOT / "results/main/raw" / m).glob("*/*.jsonl"):
        n += sum(1 for _ in open(p))
    n1 = 0
    for p in (ROOT / "results/round1/raw" / m).glob("*/*.jsonl"):
        if not p.stem.startswith("lat_"):
            n1 += sum(1 for _ in open(p))
    dec[m] = (n, n1)
F["decisions"] = {m: list(v) for m, v in dec.items()}
F["decisions_analysed"] = sum(a_ + b_ for m, (a_, b_) in dec.items() if m in SYS5) + dec["pplx_api"][0]
F["decisions_all"] = sum(a_ + b_ for a_, b_ in dec.values())
F["conditions_test"] = 1 + 20 + 4 + 1 + 15 + 5 + 2

def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 6)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


(OUT / "facts.json").write_text(json.dumps(clean(F), indent=1))
rep = ["cross-checks against the server tables (max |diff|):"] + [f"  {n}: {v:.3g}" for n, v in CHECK]
(OUT / "checks.txt").write_text("\n".join(rep) + "\n")
print("\n".join(rep))
