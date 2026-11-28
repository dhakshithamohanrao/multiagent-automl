"""Experiment B (step 8.5): every system on planted-flaw copies of the final datasets.

    python experiments/run_flaw_experiment.py --workers 3
    python experiments/run_flaw_experiment.py --flaws leak id --datasets kc1 pc1

Same resumable engine as run_benchmark.py; the default is all five flaws. Each flawed run is
scored in results/tables/flaws.csv: flaw_caught (flagged, removed or avoided) and score_drop.
Run Experiment A first, because "avoided" compares with the same system's clean test score.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_benchmark import main          # noqa: E402
from src.evaluation.flaw_injection import FLAWS      # noqa: E402

if __name__ == "__main__":
    main(default_flaws=FLAWS)
