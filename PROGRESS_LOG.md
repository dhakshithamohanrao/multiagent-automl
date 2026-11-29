# Progress log

## 2026-11-03
- Phase 0 done: Python 3.11.9 .venv, folder skeleton, requirements, .gitignore,
  experiment.yaml, helpers.py, NOTES.md, first push to GitHub.

## 2026-11-04
- Phase 1 done (to confirm): data loading, splits, metrics, plain pipeline, test_split.py.
- Phase 2 done except AutoGluon: flaml_run.py, run_benchmark.py, baselines.csv
  (plain_pipeline + flaml, 3 dev datasets x 3 seeds).

## 2026-11-05
- Phase 3 started: Ollama installed (v0.40.14). client.py not created yet.

## Next step
- 3.1-3.2: create src/llm/client.py, pip install ollama, pull the model, run the cache test.

## 2026-11-28
- Phases 4-6 done (see git log). Phase 7 code written (explainer, reporter, number test).
- Moved to the PC. Finished the 8 remaining system 5 dev runs (results/tables/baselines.csv, 45 rows).

## Next step
- 7.5: read the dev reports in results/raw/reports/ by hand. 7.6: freeze system v1 in NOTES.md.

## 2026-11-29
- Phase 7 done and system v1 frozen. Phase 8 done: 1,890 final runs (Experiments A, B, C).
- Phase 9 done: analysis tables, statistical tests, figures, docs/report.md. Experiment C rerun
  after the State-schema bug (NOTES.md).
- Phase 10: Streamlit demo with no-key example mode, README, architecture diagram, fresh-clone
  test, v1.0 tag.
- Demo hosted on Streamlit Community Cloud (demo-only), redesigned, sample CSV added; upload
  positive-class tie bug fixed; README rewritten as a full user guide with screenshots and a
  recorded example run.
