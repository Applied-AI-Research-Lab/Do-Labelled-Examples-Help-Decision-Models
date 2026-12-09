from __future__ import annotations

import argparse
import json

from .config import BUDGETS, ROUND1_RECORDS_DIR, TASKS, results_dir
from .config_round1 import BASE, DRIFT, GPU_SYSTEMS, LATENCY, POOL_DRAWS
from .utils import latest_ok, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="round1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--limit-qwen", type=int, default=None)
    ap.add_argument("--latency", action="store_true")
    a = ap.parse_args()
    pilot = a.run_name.endswith("_pilot")
    raw = results_dir(a.run_name) / "raw"
    ids = {}

    def want(task, cond, lim):
        if (task, cond) not in ids:
            ids[(task, cond)] = [r["id"] for r in read_jsonl(ROUND1_RECORDS_DIR / task / f"{cond}.jsonl")]
        return ids[(task, cond)][:lim]

    bad = []
    for m in GPU_SYSTEMS:
        lim = a.limit_qwen if m == "qwen_readout" else a.limit
        for t in TASKS:
            for c in (LATENCY if a.latency else BASE):
                need = set(want(t, c, lim))
                got = need & set(latest_ok(raw / m / t / f"{c}.jsonl"))
                if len(got) < len(need):
                    bad.append(f"{m}/{t}/{c}: {len(got)}/{len(need)}")
    clf = []
    if not a.latency:
        if pilot:
            clf = [("embedlr_b1_p2", "fomc", "k0", 400), ("setfit_b1_p2", "fomc", "k0", 400), ("modernbert_oof", "fomc", "val_k0", 100)]
        else:
            clf = [(f"{k}_b{b}_p{p}", t, "k0", 400) for k in ("embedlr", "setfit") for b in BUDGETS for p in POOL_DRAWS[1:] for t in TASKS]
            clf += [(f"{k}_oof", t, "val_k0", len(want(t, "val_k0", None))) for k in ("embedlr", "modernbert") for t in TASKS]
    for m, t, c, n in clf:
        got = len(latest_ok(raw / m / t / f"{c}.jsonl"))
        if got < n:
            bad.append(f"{m}/{t}/{c}: {got}/{n}")
    api = {}
    for m in ("jev", "pplx_api"):
        n = ok = 0
        for t in TASKS:
            for c in (LATENCY if a.latency else DRIFT + BASE):
                need = set(want(t, c, a.limit))
                n += len(need)
                ok += len(need & set(latest_ok(raw / m / t / f"{c}.jsonl")))
        api[m] = {"expected": n, "answered": ok, "complete": n == ok}
    if not a.latency:
        (results_dir(a.run_name) / "api_status.json").write_text(json.dumps(api, indent=1))
    print("API", json.dumps(api))
    for b in bad[:40]:
        print("MISSING", b)
    print(f"CHECK {a.run_name}: {'COMPLETE' if not bad else str(len(bad)) + ' files incomplete'}")
    raise SystemExit(2 if bad else 0)


if __name__ == "__main__":
    main()
