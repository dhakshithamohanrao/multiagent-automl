"""Runs INSIDE the separate AutoGluon environment (.venv-ag). Imports nothing from this project.

    python autogluon_worker.py <run_dir> <target> <time_limit_s> <seed> <num_cpus>

Reads train.csv, val.csv (validation, for the reported score) and test_features.csv from run_dir,
fits AutoGluon on the training rows only, and writes val_pred.csv and test_pred.csv
(probability of class 1, one column "prediction").
"""
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

run_dir, target = Path(sys.argv[1]), sys.argv[2]
time_limit, seed, num_cpus = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
random.seed(seed)
np.random.seed(seed)

train = pd.read_csv(run_dir / "train.csv")
val = pd.read_csv(run_dir / "val.csv")
test = pd.read_csv(run_dir / "test_features.csv")

model_dir = run_dir / "ag_models"
predictor = TabularPredictor(label=target, eval_metric="roc_auc", path=str(model_dir),
                             verbosity=0)
predictor.fit(train, time_limit=time_limit, presets="medium_quality", num_cpus=num_cpus,
              num_gpus=0)

positive = 1 if 1 in predictor.class_labels else predictor.class_labels[-1]
for frame, out in ((val.drop(columns=[target]), "val_pred.csv"), (test, "test_pred.csv")):
    proba = predictor.predict_proba(frame)[positive].to_numpy()
    pd.DataFrame({"prediction": proba}).to_csv(run_dir / out, index=False)
shutil.rmtree(model_dir, ignore_errors=True)      # models are large; only predictions are kept
print("ok", predictor.model_best)
