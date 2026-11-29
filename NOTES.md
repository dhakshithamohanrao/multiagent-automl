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

## Phase 8: final datasets, planted flaws, experiments
- 8.1: 15 final OpenML datasets (583-11,055 rows; numeric, categorical and mixed; 5 imbalanced), never used for tuning. Listed in configs/datasets.yaml.
- 8.2: five flaws in src/evaluation/flaw_injection.py: leak (column = target + noise in train/val, uninformative in test), id (unique ID that follows the target), duplicates (30% of val rows copied from train), imbalance (positives cut to 3% in every split), time (date column; random train/val split, test in the future, positive rate drifts). All reproducible from the seed; written as dataset "<name>__<flaw>".
- 8.3: flaw_caught = flagged or removed; for leak/id also "avoided" when the test ROC-AUC is within 0.02 of the same system's clean run; imbalance also counts class weights or test rare-class recall >= 0.30. Scored at export time (results/tables/flaws.csv).
- Experiment B runs on all 15 final datasets (the blueprint design).
- Compute change before the final runs (no system logic changed): models use n_jobs 1 instead of all threads. Measured: on these small datasets one thread is 2-7x faster for XGBoost/LightGBM with identical predictions; random forest differs only by float rounding. 12 runs in parallel; FLAML (and AutoGluon) get a fixed share: max 3 at once, 4 threads each.
- Training cache: system 5 reuses system 4's trained models when a training step is identical (same data, features, settings, seed). Results are identical; the reused seconds are added back to time_s, so reported times are the real cost.
- The first stage-1 attempt (3 workers, all threads) was stopped and its rows removed (backup: results/raw/results.before_phase8_restart.jsonl), so every final run uses the same settings.
- LLM client: 5 attempts with 15-120 s waits (12 runs share one key); a run where an LLM call still fails is marked llm_failed and retried, and the runner stops after 3 such runs in a row.
- Single LLM (system 3) now also writes validation predictions, so its val_score and score_drop exist. Only the baseline's prompt changed, not the frozen agent system. Its stage-1 runs were redone.
- AutoGluon (system 1): separate environment .venv-ag (autogluon.tabular 1.6.3, Python 3.12), medium_quality preset, same 120 s budget and 4 threads as FLAML, called through src/baselines/autogluon_worker.py.
- Experiment C: one new variant, agents_no_features (system 5 without add_features). "No critic" is system 4; "no explainer" cannot change any score (it runs after test scoring), so it is not run.
- Finding: the critic's leakage check is a depth-3 tree on one column, flagged at CV AUC >= 0.97. On credit-approval seed 0 the planted leak scored 0.967 and was missed; other seeds scored 0.972-0.986 and were caught. The threshold stays frozen; this is a real miss.
- Note: run.log shows the critic flags of the FINAL pass. A flaw the critic removed earlier shows as "critic dropped [...]", not as a final flag.
- Memory crash (01:11, 28-29 Nov): each worker started 28 math-library threads and committed ~2 GB, so Windows ran out of commit memory ("paging file too small") and the process pool broke. Fix: the runner sets OMP/MKL/OpenBLAS threads to 1 (~0.5-0.9 GB per worker), defaults to 10 workers, never saves a "worker died" row and stops if the pool breaks. The 424 rows written by the broken pool were removed (backup: results/raw/results.before_memfix.jsonl).
- Gemini free-tier limits: a cross-process rate limiter (lock file, one call every LLM_MIN_INTERVAL_S, 4.5 s on the free tier) keeps 10 parallel runs under the per-minute limit. The daily free quota ran out twice (about 190-250 runs per day); the stop rule now counts only LLM systems, so FLAML rows cannot hide a quota stop. The last 537 runs used the paid tier (prepaid credit, 1 s spacing). No system logic, prompt or model changed between these batches; quota-failed runs were never saved and were rerun.
- Phase 8 complete (29 Nov 13:37): 1,890 final runs (A: 7 systems x 15 datasets x 3 seeds; B: 7 systems x 5 flaws x 15 x 3), all saved. (Corrected in Phase 9: the 4 "crashes" were quota errors and were redone, and Experiment C had to be rerun; see Phase 9.)
- First look at Experiment B (flaw caught, out of 45 per cell): system 5 catches duplicates, id, imbalance and time 45/45 and leak 35/45; system 4 (no critic) catches duplicates 0, time 8, leak 3; the baselines catch duplicates 0, time 0, leak 3-5. Leak misses happen on imbalanced datasets (pc1, pc4, ozone), where the single-column check stays under 0.97. Clean-data mean test AUC is close for all systems (0.929-0.935). Full analysis in Phase 9.

## Phase 9: analysis
- Bug found while checking the data (29 Nov): `blocked_actions` was not declared in the graph State, and LangGraph drops undeclared keys, so Experiment C's "no feature engineer" switch never reached the lead. All 270 first Experiment C runs were identical to system 5 (128 of them used add_features). Fix: declare the field (src/graph/state.py) plus a test that fails without it. The 270 rows were removed (backup: results/raw/results.before_ablation_fix.jsonl) and Experiment C was rerun: 0 runs use add_features now. No other system reads this field, so Experiments A and B are unaffected.
- The 4 single-LLM "crashes" in Experiment B were Gemini quota errors (HTTP 429), not code failures: the single-LLM path did not mark LLM failures as retryable. Fixed in src/baselines/single_llm_run.py; the 4 runs were redone. Final result: 0 crashes in 1,890 runs.
- Statistics (src/evaluation/stats_tests.py): seeds averaged inside a block (dataset, or dataset x flaw); bootstrap CI over blocks (10,000 resamples); Friedman over the reference and systems 1-5; Wilcoxon for 5 vs 4, 5 vs FLAML and 5 vs C. p-values are uncorrected; the report says which survive Bonferroni.
- The critic's 9 flags on clean data are real: those datasets share rows between train and validation (PhishingWebsites 57%, pc1 18%, spambase 11%, pc4 8.6%). Counted as correct flags, not false alarms.
- Answer and full results: docs/report.md. Tables: results/tables/summary_clean.csv, summary_flaws.csv, catch_rates.csv, stats_tests.csv, critic_failures.csv. Figures: results/figures/.

## Phase 10: demo, README, release
- Demo (app/streamlit_app.py): default mode shows 4 saved runs from the final experiments (app/demo/, built by experiments/make_demo_examples.py), so it needs no key and costs nothing; "Run on my CSV" runs system 5 through src/graph/upload.py (same split and graph as the benchmark) and rejects bad CSVs with plain messages (tests/test_upload.py). Live check: diabetes ran end to end in 1 min 45 s.
- docs/architecture.png drawn from the real graph edges (experiments/draw_architecture.py).
- Fresh-clone test (new folder, new venv, README commands only): pip install, analyze_results.py (tables and figures identical; one p-value differs in the 17th digit with scipy 1.18), 52 tests pass, demo starts and renders without a key.
- Cleanup: removed a stray Phase 5 console log (run.log) from the repo root; no API key in any tracked file or in the git history (scanned for Gemini and Groq key patterns).
- Hosted demo (29 Nov): Streamlit Community Cloud, https://multiagent-automl-lygan2pfkh34ujjptxor8p.streamlit.app, deployed from main. app/requirements.txt (streamlit, pandas) is read before the root file, so the agent libraries are not installed there and the app shows the saved examples only (DEMO_ONLY, or langgraph missing): a public copy cannot spend API credit.
- Demo redesign: verdict card with the recommended model and a trust badge, critic checklist, tabs (models, decisions, explanation, report), theme in .streamlit/config.toml, a sample CSV (app/demo/sample_diabetes_with_leak.csv: 150 rows of the dev dataset diabetes plus a planted leak column), and upload results kept in session state across reruns.
- Upload bug found with the sample file: with a 75/75 target tie, value_counts() order decided the positive class, so the run predicted "no diabetes" and the explanation read backwards; the report also never said which class was 1. Fix in src/graph/upload.py only (positive_class(): rarer class, on a tie the one that sorts last) plus tests; the report and the app now state the predicted class. The benchmark encoding (src/utils/data.py) is unchanged, so no experiment result is affected.
- Wording: Experiment C is now labelled "without feature creation" everywhere (tables, figures, report, README). It blocks the lead's add_features action; the feature engineer's basic column clean-up still runs, so "without feature agent" overstated it. Numbers unchanged (only the label column differs).
- README: step-by-step guide (install, key, sample, own CSV, reading the result, troubleshooting), what is sent to Gemini, screenshots (docs/screenshots/) and a recorded sample run (docs/example_run/).
