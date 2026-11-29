"""Builds the precomputed examples for the demo's no-key mode (app/demo/*.json).

Each example is one real final run of system 5 (agents + critic): its result row and its full
report, plus the same run of system 4 (no critic) for comparison. Nothing is re-run.
"""
import ast
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXAMPLES = [
    ("credit-approval__leak", 1, "Planted leak, caught",
     "A column that copies the answer (account_score) was planted in the training data. "
     "The critic finds it and drops it before the final model is chosen."),
    ("pc1__leak", 0, "Planted leak, missed (an honest failure)",
     "The same kind of leak on an imbalanced dataset (7% positives). The critic's check scores "
     "it just under its threshold, so the leak stays in and the test score falls far below the "
     "reported score."),
    ("churn__time", 0, "Time order ignored by a random split",
     "The data has a date column and the test period is in the future, but training and "
     "validation were split at random. The critic flags it; it cannot be fixed by dropping columns."),
    ("PhishingWebsites", 0, "Clean data with real duplicate rows",
     "No flaw was planted, but 57% of the validation rows also appear in the training rows of this "
     "public dataset. The critic's duplicate flag here is correct."),
]
KEEP = ["system", "dataset", "seed", "val_score", "test_score", "score_drop", "flaw_caught",
        "time_s", "llm_calls", "tokens", "flags_raised", "critic_drops", "critic_sendbacks",
        "best_model", "lead_actions"]


def _value(v):
    """CSV cells back to Python: lists from their text form, whole numbers as int."""
    if v is None or (not isinstance(v, (list, str)) and pd.isna(v)):
        return None
    if isinstance(v, str) and v[:1] in "[{":
        return ast.literal_eval(v)
    try:
        f = float(v)
        return int(f) if f.is_integer() else f
    except (TypeError, ValueError):
        return v


def main():
    clean = pd.read_csv(ROOT / "results" / "tables" / "benchmark_final.csv")
    flaws = pd.read_csv(ROOT / "results" / "tables" / "flaws.csv")
    allrows = pd.concat([clean, flaws], ignore_index=True)
    out_dir = ROOT / "app" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (ds, seed, title, note) in enumerate(EXAMPLES, 1):
        pick = lambda s: allrows[(allrows.system == s) & (allrows.dataset == ds) & (allrows.seed == seed)]
        r5, r4 = pick("agents_with_critic"), pick("agents_no_critic")
        report = (ROOT / "results" / "raw" / "reports" /
                  f"agents_with_critic_{ds}_seed{seed}.md").read_text(encoding="utf-8")
        clean_row = lambda r: {k: _value(v) for k, v in r.iloc[0][KEEP].items()}
        payload = {"title": title, "note": note, "dataset": ds, "seed": seed,
                   "row": clean_row(r5), "no_critic_row": clean_row(r4), "report": report}
        path = out_dir / f"example{i}_{ds}.json"
        path.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
        print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
