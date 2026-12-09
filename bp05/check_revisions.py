from __future__ import annotations

import datetime as dt
import json

import numpy as np

from .config import HF_MODELS, HF_REVISIONS, REVISIONS_FILE, TASKS_DIR
from .utils import read_jsonl


def main():
    from huggingface_hub import scan_cache_dir
    repos = {r.repo_id: r for r in scan_cache_dir().repos if r.repo_type == "model"}
    info, missing = {}, []
    for key in ("clef", "pplx", "qwen", "gemma", "modernbert", "embed"):
        r = repos.get(HF_MODELS[key])
        snaps = [] if r is None else sorted(({"hash": v.commit_hash, "refs": sorted(v.refs),
                 "modified": dt.datetime.fromtimestamp(v.last_modified).isoformat(timespec="seconds")} for v in r.revisions),
                 key=lambda s: s["modified"])
        info[f"{key}_cache"] = snaps
        print(key, HF_MODELS[key], snaps)
        want = HF_REVISIONS.get(key)
        if want and want not in [s["hash"] for s in snaps]:
            missing.append((key, want))
        if key == "embed":
            main_ref = [s["hash"] for s in snaps if "main" in s["refs"]] or [s["hash"] for s in snaps][-1:]
            if not main_ref:
                missing.append((key, "any"))
            else:
                info["embed"] = main_ref[0]
        elif want:
            info[key] = want
    REVISIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    REVISIONS_FILE.write_text(json.dumps(info, indent=1))
    if missing:
        raise SystemExit(f"REVISIONS: not in the cache: {missing}")
    from .embed import embed_texts, load_model
    tok, model, device = load_model()
    worst = 1.0
    for task in ("banking77", "fomc"):
        texts = [r["text"] for r in read_jsonl(TASKS_DIR / task / "test.jsonl")][:100]
        e = embed_texts(texts, tok, model, device).astype(np.float32)
        s = np.load(TASKS_DIR / task / "emb_test.npy")[:100].astype(np.float32)
        worst = min(worst, float((e * s).sum(1).min()))
    info["embed_check_min_cosine"] = worst
    REVISIONS_FILE.write_text(json.dumps(info, indent=1))
    print("embedding check: min cosine to the stored vectors", worst)
    if worst < 0.99:
        raise SystemExit("REVISIONS: the embedding model does not reproduce the stored vectors")
    print("REVISIONS-OK")


if __name__ == "__main__":
    main()
