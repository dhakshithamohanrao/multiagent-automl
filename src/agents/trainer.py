"""Trainer agent: tunes and trains the four model types on the TRAINING split only.

Reads train_path, features, target, seed (and balance). Writes only `models` and `tuned_params`.
Tuning uses cross-validation inside the training data, so the validation split stays clean
for the evaluator and the locked test set is never touched.
"""
import hashlib
import json
import logging
import os
import pickle
import time

import pandas as pd

from src.agents.feature_engineer import select_xy
from src.graph.state import State
from src.tools.ml_tools import train_model, tune_model
from src.utils.helpers import PROJECT_ROOT, load_config

log = logging.getLogger(__name__)

# Training cache. Systems 4 and 5 are identical until the critic acts, so their training steps
# are often exactly the same (same data, features, settings and seed; training is deterministic).
# System 5 then reuses system 4's trained models instead of training them again. The seconds the
# original training took are counted in REUSED_SECONDS, and the runner adds them to time_s, so
# the reported time stays the real cost of a run.
CACHE_DIR = PROJECT_ROOT / "results" / "raw" / "train_cache"
USE_CACHE = os.getenv("TRAIN_CACHE", "1") == "1"
REUSED_SECONDS = [0.0]


def _cache_key(df: pd.DataFrame, state: dict, names: list, n_trials: int, timeout_s) -> str:
    models_cfg = (PROJECT_ROOT / "configs" / "models.yaml").read_bytes()
    parts = [pd.util.hash_pandas_object(df, index=True).values.tobytes(), models_cfg,
             json.dumps([state["features"], state.get("extra_features"), state["target"],
                         bool(state.get("balance", False)), int(n_trials), timeout_s,
                         int(state.get("seed", 0)), list(names)], default=str).encode()]
    h = hashlib.sha256()
    for part in parts:
        h.update(part)
    return h.hexdigest()[:32]


def run_trainer(state: State, models: list | None = None, n_trials: int | None = None) -> State:
    cfg = load_config()
    names = models or cfg["models"]
    base_trials = n_trials or cfg["optuna_trials"]
    n_trials = base_trials + state.get("extra_trials", 0)                      # tune_more adds trials
    timeout_s = None                                  # trial count only, so runs are reproducible
    if cfg.get("tuning_timeout", False):
        timeout_s = cfg["time_budget_s"] / len(names) * (n_trials / base_trials)    
    seed = state.get("seed", 0)
    balance = state.get("balance", False)

    df = pd.read_csv(state["train_path"])
    X, y = select_xy(df, state["features"], state["target"], state.get("extra_features"))

    cache_file = None
    if USE_CACHE and timeout_s is None:              # only reproducible (trial-count) training is cached
        cache_file = CACHE_DIR / f"{_cache_key(df, state, names, n_trials, timeout_s)}.pkl"
        if cache_file.exists():
            try:
                with open(cache_file, "rb") as f:
                    hit = pickle.load(f)
                REUSED_SECONDS[0] += hit["seconds"]
                return {**state, "models": hit["models"], "tuned_params": hit["tuned"]}
            except Exception as e:                   # a broken cache file is just ignored
                log.warning("Training cache unreadable (%s); training again.", e)
    t0 = time.perf_counter()

    trained, tuned = {}, {}
    for name in names:
        try:
            params, cv_auc = tune_model(name, X, y, n_trials=n_trials, seed=seed,
                                        balance=balance, timeout_s=timeout_s)
            trained[name] = train_model(name, X, y, params=params, seed=seed, balance=balance)
            tuned[name] = {"params": params, "cv_auc": round(cv_auc, 4)}
        except Exception as e:
            log.warning("Tuning %s failed (%s). Trying default settings.", name, e)
            try:
                trained[name] = train_model(name, X, y, seed=seed, balance=balance)
                tuned[name] = {"params": {}, "cv_auc": None}
            except Exception as e2:                      # one failing model must not stop the others
                log.warning("Model %s skipped: %s", name, e2)

    if not trained:
        raise RuntimeError("The trainer could not train any model.")
    if cache_file is not None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            pickle.dump({"models": trained, "tuned": tuned,
                         "seconds": round(time.perf_counter() - t0, 2)}, f)
        os.replace(tmp, cache_file)                  # atomic: parallel runs never see half a file
    return {**state, "models": trained, "tuned_params": tuned}


# ---------- checkpoint runner ----------

if __name__ == "__main__":
    import argparse
    import json
    import time

    from src.agents.feature_engineer import run_feature_engineer
    from src.agents.profiler import run_profiler
    from src.evaluation.metrics import TARGET_COL
    from src.utils.helpers import PROJECT_ROOT

    ap = argparse.ArgumentParser(description="Step 4.5 checkpoint: tune and train all models.")
    ap.add_argument("name", help="dataset name, for example credit-g")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=None)
    args = ap.parse_args()

    train_path = PROJECT_ROOT / "data" / "processed" / f"{args.name}_seed{args.seed}_train.csv"
    state: State = {
        "dataset_name": args.name,
        "goal": "predict the target column",
        "target": TARGET_COL,
        "seed": args.seed,
        "train_path": str(train_path),
    }
    state = run_profiler(state, use_llm=False)
    state = run_feature_engineer(state)

    t0 = time.time()
    state = run_trainer(state, n_trials=args.trials)
    print(f"trained {list(state['models'])} in {time.time() - t0:.1f}s")
    print(json.dumps({k: v["cv_auc"] for k, v in state["tuned_params"].items()}, indent=2))