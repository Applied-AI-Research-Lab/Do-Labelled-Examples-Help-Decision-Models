from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = PROJECT_ROOT / "data"
TASKS_DIR = DATA_DIR / "tasks"
RECORDS_DIR = DATA_DIR / "records"
RESULTS_ROOT = PROJECT_ROOT / "results"
ROUND1 = os.environ.get("BP05_ROUND1") == "1"

SEED = 20261010
TASKS = ["banking77", "bitext", "fomc", "tw_topic"]
TEST_N = 400
TRAIN_CAP = 15000
DEDUP_COSINE = 0.95

K_VALUES = [2, 4, 8, 16]
BUDGETS = [1, 4, 16]
CONDITIONS = (["k0"] + [f"k{k}_{s}" for k in K_VALUES for s in ("rand1", "rand2", "knn")] + ["k8_len"]
              + [f"k8_knn_b{b}" for b in BUDGETS])
ALL_CONDITIONS = CONDITIONS

JEV = {
    "base_url": os.environ.get("TYPESAFE_BASE_URL", "https://api.typesafe.ai/v1/systemone"),
    "model": os.environ.get("JEV_MODEL", "jev-1.13.0"),
    "api_key_env": "TYPESAFE_API_KEY",
    "usd_per_m_input": 0.042,
    "concurrency": int(os.environ.get("JEV_CONCURRENCY", "12")),
    "timeout_s": 60.0,
    "max_retries": 8,
}
PPLX_API = {
    "base_url": os.environ.get("PPLX_BASE_URL", "https://api.perplexity.ai/v1/decisions"),
    "model": os.environ.get("PPLX_MODEL", "pplx-decider-v1.1-27b"),
    "api_key_env": "PERPLEXITY_API_KEY",
    "usd_per_m_input": 0.02,
    "concurrency": int(os.environ.get("PPLX_CONCURRENCY", "8")),
    "timeout_s": 90.0,
    "max_retries": 8,
}
API_PROVIDERS = {"jev": JEV, "pplx_api": PPLX_API}

HF_MODELS = {
    "clef": "Cloudflare/clef",
    "clef_flash": "Cloudflare/clef-flash",
    "pplx": "perplexity-ai/pplx-decider-v1.1-27b",
    "qwen": "Qwen/Qwen3.8-27B-FP8",
    "gemma": "google/gemma-4-31B-it",
    "embed": "Qwen/Qwen3-Embedding-0.6B",
    "modernbert": "answerdotai/ModernBERT-large",
    "mac_readout": "Qwen/Qwen3-0.6B",
}

HF_REVISIONS = {
    "clef": "0b331204bb13fbd2ca93a64df1956f5b55478ce5",
    "pplx": "6195aa55a72ae21e503c8a60198f7b390d42adb5",
    "qwen": "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a",
    "gemma": "842da3794eaa0b77d5f08bae87a17459d91ff475",
    "modernbert": "45bb4654a4d5aaff24dd11d4781fa46d39bf8c13",
}
ROUND1_RECORDS_DIR = DATA_DIR / "records_round1"
REVISIONS_FILE = ROUND1_RECORDS_DIR / "revisions.json"


def revision(key: str) -> str | None:
    if key in HF_REVISIONS:
        return HF_REVISIONS[key]
    if REVISIONS_FILE.exists():
        return json.loads(REVISIONS_FILE.read_text()).get(key)
    return None


READOUT_TOP_LOGPROBS = 64
READOUT_PRUNE = 1e-5
VLLM_MAX_MODEL_LEN = 8192
VLLM_GPU_MEM = float(os.environ.get("VLLM_GPU_MEM", "0.90"))
THINK = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 4096, "reasoning_effort": "low"}

GPU_HOUR_USD = 2.50
BOOTSTRAP_N = 10000


def results_dir(run_name: str = "main") -> Path:
    return RESULTS_ROOT / run_name


def raw_path(run_name: str, model: str, task: str, condition: str) -> Path:
    return results_dir(run_name) / "raw" / model / task / f"{condition}.jsonl"


def records_path(task: str, condition: str) -> Path:
    return (ROUND1_RECORDS_DIR if ROUND1 else RECORDS_DIR) / task / f"{condition}.jsonl"


def conditions_for(task: str, model: str) -> list[str]:
    if ROUND1:
        from .config_round1 import round1_conditions_for
        return round1_conditions_for(model)
    if model == "modernbert" or model.startswith("embedlr"):
        return ["k0"]
    return list(CONDITIONS)
