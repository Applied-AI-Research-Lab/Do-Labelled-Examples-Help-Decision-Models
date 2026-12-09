from .config import API_PROVIDERS, BUDGETS, K_VALUES

POOL_DRAWS = [1, 2, 3, 4, 5]
RAND_DRAWS = [1, 2, 3, 4, 5]
N_FIXED = 5
VAL_N = 1000
LAT_N = 100
RUN_NAME = "round1"

VAL = ["val_k0", "val_k16_rand1", "val_k16_knn"]
POOLS = [f"k8_knn_b{b}_p{p}" for b in BUDGETS for p in POOL_DRAWS[1:]]
DRAWS = [f"k{k}_rand{d}" for k in K_VALUES for d in RAND_DRAWS[2:]]
FIXED = [f"k8_fixed{i}" for i in range(1, N_FIXED + 1)]
MECH = ["k8_knn_nolab", "k8_knn_shuf"]
DRIFT = ["drift_k0", "drift_k16_knn"]
LATENCY = ["lat_k0", "lat_k8_knn", "lat_k16_knn"]
BASE = VAL + POOLS + DRAWS + FIXED + MECH
SYSTEMS = ["jev", "pplx_api", "pplx", "clef", "qwen_readout", "gemma_readout"]
GPU_SYSTEMS = ["pplx", "clef", "qwen_readout", "gemma_readout"]


def round1_conditions_for(model: str) -> list[str]:
    return (DRIFT + BASE) if model in API_PROVIDERS else list(BASE)
