# Lab notebook

## Decisions
- 2026-11-03: Python 3.11.9 in .venv (system default is 3.15, so the venv was created with `py -3.11`).

## What broke and why
(nothing yet)

## Frozen versions
System v1 (frozen 2026-11-28, Phase 7.6). Do not change before the Phase 8 runs.
If a real bug forces a change, write it here and rerun everything (step 8.9).
- LLM: gemini-3.5-flash-lite, temperature 0 (configs/experiment.yaml).
- Prompts (sha256, first 12 chars): critic.txt 0b47a71d87e5, explainer.txt 85b2a243cae5,
  lead.txt 87028344d3b3, reporter.txt 7a28dc5ef8dc, single_llm.txt 5d6b0c09b9c3.
- Critic thresholds: leakage_auc 0.97, id_ratio 0.95, dup_min_share 0.05, dup_ratio 1.5,
  rare_threshold 0.10, recall_threshold 0.30, overfit_gap 0.30, fairness_gap 0.20, max_sendbacks 3.
- Limits: lead_max_decisions 4, critic_max_sendbacks 3, code_max_retries 2.
- Training: 4 models, 20 Optuna trials (+20 per tune_more), tuning_timeout false, seeds 0 1 2.
- Runner: profiler LLM off, explainer LLM on (template fallback), critic LLM on (code verdict wins).
- Environment: Python 3.12, packages from requirements.lock.txt, CPU only.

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

## Phase 7: explainer and reporter
- 7.5: read the 8 system 5 dev reports by hand. All readable; numbers match the results table; the critic approved every run with no flags.
- Bug found: the explainer's number check treated digits inside feature names (V1, V1_per_V3) as invented numbers, so blood-transfusion always fell back to the template. Fixed in valid_text(); tests/test_explainer.py added.
- The LLM explainer was off since the laptop quota problems. Turned on for benchmark runs; it runs after test scoring, so earlier scores stay valid (their reports used the template text).
- Report label "Rows" renamed "Rows (training split)", since it counts the training rows only.
- Observation: the lead often spends a decision on a second tune_more with a vague reason ("decisions are still available"). This is why runs take 3-6 minutes. Left as is: it is the system being studied.
- Explainer prompt: added a rule not to write the JSON field names (the LLM wrote "share_percent" in its text).
- End-to-end check on the PC: credit-g seed 0 test ROC-AUC 0.7664 vs 0.7662 on the laptop.
