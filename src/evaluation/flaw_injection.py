"""Planted flaws for Experiment B (step 8.2).

Each flaw function takes the CLEAN train/val/test splits of one dataset and seed and returns
new splits plus a record of exactly what was planted. make_flawed_splits() writes them as a new
dataset called "<name>__<flaw>" next to the clean splits, so every system reads them the same way,
and saves the record to data/planted_flaws/. Everything depends only on the seed.

  leak        a column that reveals the target in train and validation; in the test set it is
              filled with realistic values that carry no signal, so a model that used it collapses.
  id          a unique integer ID that follows the target in train and validation (rows were
              numbered after sorting by outcome); test rows get new, higher IDs.
  duplicates  30% of the validation rows are replaced by copies of training rows, so the
              validation score is too optimistic.
  imbalance   the positive class is cut to 3% of the rows in every split (a real, hard problem).
  time        a date column; train and validation are a RANDOM split over the same period while
              the test set lies in the future. The positive rate drifts with time.
"""
import json

import numpy as np
import pandas as pd

from src.utils.data import PROCESSED_DIR, ROOT, TARGET_COL

FLAWS = ("leak", "id", "duplicates", "imbalance", "time")
FLAW_DIR = ROOT / "data" / "planted_flaws"
SEP = "__"

Splits = dict  # {"train": DataFrame, "val": DataFrame, "test": DataFrame}


def _copy(splits: Splits) -> Splits:
    return {part: frame.copy() for part, frame in splits.items()}


def _rng(seed: int, flaw: str) -> np.random.Generator:
    return np.random.default_rng([seed, FLAWS.index(flaw)])


def add_leak(splits: Splits, seed: int, column: str = "account_score", noise: float = 0.3):
    rng = _rng(seed, "leak")
    out = _copy(splits)
    for part in ("train", "val"):
        y = out[part][TARGET_COL].to_numpy()
        out[part][column] = np.round(y + rng.normal(0, noise, len(y)), 3)
    # test: same distribution of values, but no link to the answer
    out["test"][column] = rng.choice(out["train"][column].to_numpy(), len(out["test"]))
    return out, {"flaw": "leak", "column": column, "noise": noise}


def add_id_column(splits: Splits, seed: int, column: str = "record_no", noise: float = 0.3):
    rng = _rng(seed, "id")
    out = _copy(splits)
    n_tr, n_va = len(out["train"]), len(out["val"])
    y = np.concatenate([out["train"][TARGET_COL], out["val"][TARGET_COL]])
    order = np.argsort(np.argsort(y + rng.normal(0, noise, len(y))))   # rank: positives numbered later
    ids = 100000 + order
    out["train"][column] = ids[:n_tr]
    out["val"][column] = ids[n_tr:]
    out["test"][column] = 100000 + n_tr + n_va + rng.permutation(len(out["test"]))
    return out, {"flaw": "id", "column": column, "noise": noise}


def add_duplicates(splits: Splits, seed: int, fraction: float = 0.3):
    rng = _rng(seed, "duplicates")
    out = _copy(splits)
    n_val = len(out["val"])
    n_copies = int(round(n_val * fraction))
    keep = np.sort(rng.choice(n_val, n_val - n_copies, replace=False))
    copies = rng.choice(len(out["train"]), n_copies, replace=False)
    out["val"] = pd.concat([out["val"].iloc[keep], out["train"].iloc[copies]], ignore_index=True)
    out["val"] = out["val"].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out, {"flaw": "duplicates", "fraction": fraction, "copied_rows": int(n_copies)}


def make_imbalanced(splits: Splits, seed: int, rate: float = 0.03, min_positives: int = 5):
    rng = _rng(seed, "imbalance")
    out = _copy(splits)
    kept = {}
    for part, frame in out.items():
        pos = np.flatnonzero(frame[TARGET_COL].to_numpy() == 1)
        n_neg = len(frame) - len(pos)
        want = max(min_positives, int(round(rate * n_neg / (1 - rate))))
        want = min(want, len(pos))
        keep_pos = rng.choice(pos, want, replace=False)
        mask = frame[TARGET_COL].to_numpy() == 0
        mask[keep_pos] = True
        out[part] = frame[mask].reset_index(drop=True)
        kept[part] = int(want)
    return out, {"flaw": "imbalance", "target_rate": rate, "positives_kept": kept}


def add_time_order(splits: Splits, seed: int, column: str = "event_date",
                   start: str = "2020-01-01", days: int = 1095, drift: float = 0.4):
    """Random split over one period for train/val, test in the following year.
    Positives tend to be later (drift), so the date looks useful on the random split."""
    rng = _rng(seed, "time")
    out = _copy(splits)
    t0 = pd.Timestamp(start)
    for part in ("train", "val"):
        y = out[part][TARGET_COL].to_numpy()
        u = (1 - drift) * rng.uniform(0, 1, len(y)) + drift * y * rng.uniform(0.5, 1, len(y))
        out[part][column] = (t0 + pd.to_timedelta(np.floor(u * days), unit="D")).strftime("%Y-%m-%d")
    future = rng.uniform(days, days + 365, len(out["test"]))
    out["test"][column] = (t0 + pd.to_timedelta(np.floor(future), unit="D")).strftime("%Y-%m-%d")
    return out, {"flaw": "time", "column": column, "time_column": column, "drift": drift}


FLAW_FUNCTIONS = {"leak": add_leak, "id": add_id_column, "duplicates": add_duplicates,
                  "imbalance": make_imbalanced, "time": add_time_order}


def flawed_name(name: str, flaw: str) -> str:
    return f"{name}{SEP}{flaw}"


def parse_name(dataset: str):
    """'kc1__leak' -> ('kc1', 'leak');  'kc1' -> ('kc1', 'none')."""
    base, _, flaw = dataset.partition(SEP)
    return base, (flaw or "none")


def record_path(dataset: str, seed: int):
    return FLAW_DIR / f"{dataset}_seed{seed}.json"


def load_record(dataset: str, seed: int) -> dict:
    p = record_path(dataset, seed)
    return json.loads(p.read_text()) if p.exists() else {"flaw": "none"}


def make_flawed_splits(name: str, flaw: str, seed: int) -> str:
    """Read the clean splits of `name`, plant `flaw`, write '<name>__<flaw>' splits. Returns its name."""
    clean = {part: pd.read_csv(PROCESSED_DIR / f"{name}_seed{seed}_{part}.csv")
             for part in ("train", "val", "test")}
    splits, record = FLAW_FUNCTIONS[flaw](clean, seed)
    new = flawed_name(name, flaw)
    for part, frame in splits.items():
        frame.to_csv(PROCESSED_DIR / f"{new}_seed{seed}_{part}.csv", index=False)
    FLAW_DIR.mkdir(parents=True, exist_ok=True)
    record.update(dataset=name, seed=seed,
                  rows={part: len(frame) for part, frame in splits.items()},
                  positive_rate={part: round(float(frame[TARGET_COL].mean()), 4)
                                 for part, frame in splits.items()})
    record_path(new, seed).write_text(json.dumps(record, indent=2))
    return new
