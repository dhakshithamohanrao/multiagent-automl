# Lab notebook

## Decisions
- 2026-11-03: Python 3.11.9 in .venv (system default is 3.15, so the venv was created with `py -3.11`).

## What broke and why
(nothing yet)

## Frozen versions
(prompts and thresholds are recorded here in Phase 7)

## Phase 3: single-LLM baseline
- Ran on credit-g, diabetes, blood-transfusion, seeds 0-2: 9 of 9 runs finished, none crashed.
- Gemini calls took 8-230 s and sometimes hung with no timeout. Fixed with the new client: 120 s timeout, 3 attempts, cache in results/raw/llm_cache.jsonl.
- Placeholder names (NAME2, NAME3, DEV2, DEV3) typed into a loop caused FileNotFoundError. Not a system bug.
- Reruns appended duplicate rows to results.jsonl. Deduplicated by run_id.
- Random forest scores changed between identical runs because tuning was cut off by a time limit. Fixed by tuning with a fixed trial count (tuning_timeout: false). Three identical runs confirmed it.

## Phase 6: critic (system 5)
- Moved from the laptop to a PC (i7-14700F, 32 GB). New .venv uses Python 3.12 (3.11 not installed); packages from requirements.lock.txt, all 20 tests pass.
- results/raw/ is gitignored, so results.jsonl was rebuilt from results/tables/baselines.csv to keep the benchmark resumable. The LLM cache from the laptop was not carried over.
- The "critic loop" on the laptop was not an infinite loop: each lead decision (max 4) retrains all models with Optuna, so one run took 829 s. On the PC the remaining runs took 166-389 s.
- 9/9 system 5 dev runs finished: no crashes, no lead fallbacks, 0 critic send-backs, 0 flags on clean data (no false alarms). Mean test ROC-AUC 0.787 vs 0.786 for system 4.
