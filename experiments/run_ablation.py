"""Experiment C (step 8.6, optional): the agent system with one part removed at a time.

    python experiments/run_ablation.py              # clean data and all five flaws

Variants:
  no critic        = system 4 (agents_no_critic), already run in Experiments A and B
  no feature agent = agents_no_features (system 5, but the lead may not choose add_features)
  no explainer     = not run: the explainer works after test scoring, so it cannot change a score;
                     its effect is only on the report text (noted in the write-up)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_benchmark import ABLATION_NAMES, main   # noqa: E402
from src.evaluation.flaw_injection import FLAWS              # noqa: E402

if __name__ == "__main__":
    main(default_flaws=("none", *FLAWS), default_systems=ABLATION_NAMES)
