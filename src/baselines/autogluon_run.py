"""System 1: AutoGluon, with the same time budget as FLAML.

AutoGluon needs its own environment (.venv-ag, see README), so it runs as a separate process
(autogluon_worker.py). This module stays in the main environment: it hands over the training and
validation rows, and scores the test predictions with score_on_test(), like every other system.
"""
import shutil
import subprocess
import time

import pandas as pd

from src.evaluation.metrics import compute_metrics, score_on_test
from src.utils.data import ROOT, TARGET_COL, load_split
from src.utils.helpers import load_config

AG_PYTHON = ROOT / ".venv-ag" / "Scripts" / "python.exe"
WORKER = ROOT / "src" / "baselines" / "autogluon_worker.py"
AG_THREADS = 4          # same CPU share as FLAML


def _r(x):
    return None if x is None else round(float(x), 4)


def run_autogluon(name: str, seed: int) -> dict:
    t0 = time.time()
    budget = load_config().get("time_budget_s", 120)
    row = {"system": "autogluon", "dataset": name, "seed": seed}
    run_dir = ROOT / "results" / "raw" / "autogluon" / f"{name}_seed{seed}"
    try:
        if not AG_PYTHON.exists():
            raise RuntimeError("AutoGluon environment .venv-ag is not installed")
        run_dir.mkdir(parents=True, exist_ok=True)
        train, val = load_split(name, seed, "train"), load_split(name, seed, "val")
        train.to_csv(run_dir / "train.csv", index=False)
        val.to_csv(run_dir / "val.csv", index=False)
        val_auc = {}

        def predict_fn(X_test):
            X_test.to_csv(run_dir / "test_features.csv", index=False)
            res = subprocess.run([str(AG_PYTHON), str(WORKER), str(run_dir), TARGET_COL,
                                  str(budget), str(seed), str(AG_THREADS)],
                                 capture_output=True, text=True, timeout=budget * 5)
            if res.returncode != 0:
                raise RuntimeError(f"AutoGluon failed: {res.stderr[-400:]}")
            vp = pd.read_csv(run_dir / "val_pred.csv")["prediction"].to_numpy()
            val_auc["roc_auc"] = compute_metrics(val[TARGET_COL], vp)["roc_auc"]
            row["best_model"] = res.stdout.strip().split()[-1]
            return pd.read_csv(run_dir / "test_pred.csv")["prediction"].to_numpy()

        test = score_on_test(name, seed, predict_fn)
        v = val_auc["roc_auc"]
        row.update(val_score=_r(v), test_score=_r(test["roc_auc"]),
                   score_drop=_r(v - test["roc_auc"]), test_f1=_r(test["f1"]),
                   test_balanced_accuracy=_r(test["balanced_accuracy"]),
                   test_rare_class_recall=_r(test["rare_class_recall"]))
    except Exception as e:                       # a crash is a result, not hidden
        row.update(crashed=True, error=f"{type(e).__name__}: {str(e)[:400]}")
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
    row.update(time_s=round(time.time() - t0, 1), llm_calls=0, tokens=0, cost=0.0)
    return row


if __name__ == "__main__":
    import sys
    print(run_autogluon(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0))
