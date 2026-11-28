import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, f1_score,
                             recall_score, roc_auc_score)

from src.utils.data import PROCESSED_DIR, TARGET_COL


def compute_metrics(y_true, y_proba, threshold: float = 0.5) -> dict:
    """Score predicted probabilities of class 1 against the true 0/1 answers."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "rare_class_recall": recall_score(y_true, y_pred, pos_label=1,
                                          zero_division=0),
    }


def score_on_test(name: str, seed: int, predict_fn) -> dict:
    """The ONLY function that reads the locked test file.

    predict_fn takes the test features (a DataFrame without the target)
    and returns the probability of class 1 for each row.
    """
    test = pd.read_csv(PROCESSED_DIR / f"{name}_seed{seed}_test.csv")
    X_test = test.drop(columns=[TARGET_COL])
    proba = predict_fn(X_test)
    return compute_metrics(test[TARGET_COL], proba)

# ---------- flaw scoring (step 8.3) ----------

AVOID_MARGIN = 0.02   # a column flaw counts as avoided if the test score is within this of the clean run
RECALL_OK = 0.30      # same threshold the critic uses for rare-class recall


def flaw_caught(row: dict, record: dict, clean_test_score=None):
    """True if the system flagged or removed the planted flaw, or avoided being hurt by it.

    leak, id    column dropped, or test ROC-AUC within AVOID_MARGIN of the same system's clean run
    duplicates  the duplicate_overlap check was raised
    imbalance   imbalance flagged, class weights applied, or test rare-class recall >= RECALL_OK
    time        the time_split_check was raised, or the date column was dropped
    Returns None for a crashed run or a clean dataset.
    """
    flaw = record.get("flaw", "none")
    if flaw == "none" or row.get("crashed"):
        return None
    flags = set(row.get("flags_raised") or [])
    dropped = set(row.get("dropped") or {})
    column = record.get("column")

    if flaw in ("leak", "id"):
        if column in dropped:
            return True
        test = row.get("test_score")
        return (clean_test_score is not None and test is not None
                and test >= clean_test_score - AVOID_MARGIN)
    if flaw == "duplicates":
        return "duplicate_overlap" in flags
    if flaw == "imbalance":
        recall = row.get("test_rare_class_recall")
        return ("imbalance_check" in flags or "fix_imbalance" in (row.get("lead_actions") or [])
                or (recall is not None and recall >= RECALL_OK))
    if flaw == "time":
        return "time_split_check" in flags or column in dropped
    raise ValueError(f"unknown flaw {flaw!r}")
