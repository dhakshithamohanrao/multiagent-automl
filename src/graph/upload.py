"""Run system 5 (agents + critic) on one CSV a user uploads in the demo.

The uploaded table goes through exactly the same path as the benchmark datasets: target renamed
to `target` and encoded 0/1 (rarer class = 1), locked 60/20/20 split, then the agent graph.
Bad input is rejected with a plain message before anything runs.
"""
import hashlib

import pandas as pd

from src.graph.runner import run_agents_with_critic
from src.utils.data import ROOT, TARGET_COL, make_splits

MIN_ROWS = 100
MIN_PER_CLASS = 10
MAX_ROWS = 50_000
MAX_COLUMNS = 200


def check_csv(df: pd.DataFrame, target: str) -> list:
    """Problems that stop a run, as sentences a user can act on. Empty list = OK."""
    problems = []
    if df.empty or df.shape[1] < 2:
        return ["The file has no data, or only one column. It needs feature columns and a target."]
    if target not in df.columns:
        return [f"Column '{target}' is not in the file."]
    if len(df) < MIN_ROWS:
        problems.append(f"Only {len(df)} rows. At least {MIN_ROWS} are needed for a train, "
                        "validation and test split.")
    if len(df) > MAX_ROWS:
        problems.append(f"{len(df):,} rows is more than this demo handles ({MAX_ROWS:,}).")
    if df.shape[1] - 1 > MAX_COLUMNS:
        problems.append(f"{df.shape[1] - 1} feature columns is more than this demo handles "
                        f"({MAX_COLUMNS}).")
    y = df[target]
    if y.isna().any():
        problems.append(f"The target has {int(y.isna().sum())} empty values. Remove those rows.")
    counts = y.dropna().value_counts()
    if len(counts) != 2:
        problems.append(f"The target must have exactly 2 classes; '{target}' has {len(counts)}. "
                        "This system does binary classification only.")
    elif counts.min() < MIN_PER_CLASS:
        problems.append(f"The rarer class has only {int(counts.min())} rows. At least "
                        f"{MIN_PER_CLASS} are needed.")
    return problems


def positive_class(y: pd.Series):
    """The class encoded as 1: the rarer one, as for every benchmark dataset.

    On a tie, value_counts() order is arbitrary, so pick the class that sorts last
    (1 over 0, "yes" over "no", True over False): the usual meaning of "positive".
    """
    counts = y.value_counts()
    rarest = [c for c, n in counts.items() if n == counts.min()]
    return sorted(rarest, key=str)[-1]


def prepare(df: pd.DataFrame, target: str, seed: int = 0) -> str:
    """Encode the target, write the locked splits and return the dataset name to run on."""
    positive = positive_class(df[target])
    data = df.drop(columns=[target]).copy()
    data[TARGET_COL] = (df[target] == positive).astype(int).values
    digest = hashlib.sha1(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    name = f"upload_{digest.hexdigest()[:10]}"
    make_splits(data, name, seed)
    return name


def run_upload(df: pd.DataFrame, target: str, seed: int = 0) -> dict:
    """Returns {"row": result row, "report": markdown report} for system 5 on the upload."""
    name = prepare(df, target, seed)
    row = run_agents_with_critic(name, seed)
    path = ROOT / "results" / "raw" / "reports" / f"agents_with_critic_{name}_seed{seed}.md"
    report = path.read_text(encoding="utf-8") if path.exists() else ""
    positive = positive_class(df[target])
    note = (f"**Predicted class (1):** `{target} = {positive}`. Scores, rare-class recall and "
            "the explanation all refer to this class.  \n")
    report = report.replace("**Best model:**", note + "**Best model:**", 1)
    return {"row": row, "report": report, "positive_class": str(positive)}
