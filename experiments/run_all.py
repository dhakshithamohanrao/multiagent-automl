"""Step 8.7: rebuild every result from scratch, in order. Resumable: finished runs are skipped.

    python experiments/run_all.py
    python experiments/run_all.py --skip-autogluon     (if .venv-ag is not installed)

  1. Experiment A  clean benchmark, five systems, all final datasets
  2. Experiment B  planted flaws, same systems
  3. AutoGluon     system 1 on A and B (separate environment .venv-ag)
  4. Experiment C  ablation: agents without the feature agent, clean and flawed
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_benchmark import ABLATION_NAMES, main   # noqa: E402
from src.evaluation.flaw_injection import FLAWS              # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-autogluon", action="store_true")
    ap.add_argument("--workers", default="12")
    args = ap.parse_args()
    w = ["--workers", args.workers]

    main(w)                                                            # A
    main(w, default_flaws=FLAWS)                                       # B
    if not args.skip_autogluon:
        main(w + ["--systems", "autogluon"])                           # A, system 1
        main(w + ["--systems", "autogluon"], default_flaws=FLAWS)      # B, system 1
    main(w, default_flaws=("none", *FLAWS), default_systems=ABLATION_NAMES)   # C
