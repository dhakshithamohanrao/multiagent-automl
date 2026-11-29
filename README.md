# Trustworthy multi-agent AutoML: does a critic agent help?

A team of LLM agents builds tabular classifiers. A **critic agent** checks the team's work for data
leaks, ID columns, duplicate rows, class imbalance and time-order problems before a result is
accepted. This repository compares that system with AutoGluon, FLAML and a single LLM writing code,
on 15 public datasets with and without planted flaws, and reports what it found, including where
it fails.

**Question.** Does adding a critic agent make automatically built models more trustworthy, meaning
fewer silent mistakes and a smaller gap between the score a system reports and its score on truly
unseen data?

**Answer.** Yes, on flawed data, by a wide margin. The system with the critic caught **96%** of
planted flaws, against **17-27%** for AutoGluon, FLAML and the single LLM and **44%** for the same
agents without the critic. Its reported score was on average **0.022** ROC-AUC above the unseen
score, against 0.066-0.074 for the tools. On clean data all systems are statistically tied
(test ROC-AUC 0.929-0.935, Friedman p = 0.23), and the critic system is about 10x slower than
AutoGluon. Full analysis: [docs/report.md](docs/report.md).

![Architecture](docs/architecture.png)

## Key results

1,890 final runs: 7 systems x 15 datasets x 3 seeds, on clean data (Experiment A) and with five
planted flaws (Experiment B), plus an ablation (Experiment C).

| System | Clean test ROC-AUC | Flaws caught | Silent mistakes (of 225) | Score gap on flawed data | Time / run |
|---|---|---|---|---|---|
| Plain pipeline (reference) | 0.929 | 18% | 185 | 0.083 | 2 s |
| 1 AutoGluon | 0.935 | 17% | 187 | 0.074 | 29 s |
| 2 FLAML | 0.931 | 20% | 179 | 0.066 | 120 s |
| 3 Single LLM | 0.930 | 27% | 164 | 0.062 | 26 s |
| 4 Agents, no critic | 0.932 | 44% | 127 | 0.057 | 320 s |
| **5 Agents + critic** | **0.932** | **96%** | **10** | **0.022** | 315 s |
| 5 without feature agent (C) | 0.930 | 96% | 10 | 0.022 | 206 s |

![Flaws caught](results/figures/fig1_flaw_catch_rates.png)

What the results say, in short:

- The gain comes from the critic, not from having several agents: system 4 (same team, no critic)
  misses every duplicate flaw, 37 of 45 time flaws and 42 of 45 leaks.
- The critic's 10 misses are all planted leaks that scored just under its 0.97 detection threshold,
  9 of them on imbalanced datasets. A fixed threshold is the wrong test for rare classes.
- Removing the feature-engineer agent changes nothing for trust and saves 35% of the run time.

## Quick start

Python 3.11 or 3.12. On macOS or Linux, activate with `source .venv/bin/activate`.

```
git clone https://github.com/dhakshithamohanrao/multiagent-automl.git && cd multiagent-automl
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python experiments/analyze_results.py
streamlit run app/streamlit_app.py
```

Step 4 rebuilds every table, statistical test and figure in `results/` from the committed result
files, in about 10 seconds (checked on a fresh clone: identical output). For the exact library
versions used, install `requirements.lock.txt` instead. Step 5 opens the demo; its default mode shows real runs from the
experiments and needs no API key.

### Run the agents yourself

Add a Gemini API key to a `.env` file in the project folder:

```
LLM_API_KEY=your-key-here
```

Then either upload your own CSV in the demo ("Run on my CSV", binary classification, a few
minutes per run), or rerun the experiments. Datasets download from OpenML on first use, and runs
that already finished are skipped.

```
python experiments/run_all.py --skip-autogluon   # Experiments A, B and C
python experiments/progress.py --watch           # live progress table
```

The full rerun is 1,890 runs: most of a day on a 20-core PC with 10 runs in parallel, and a few
thousand LLM calls, which is more than Gemini's free daily quota (the runs resume where they
stopped).
AutoGluon runs in its own environment (`.venv-ag`, `requirements-autogluon.lock.txt`).

## Folder tree

```
app/            streamlit_app.py (the demo), demo/ (precomputed example runs)
configs/        datasets.yaml, experiment.yaml (seeds, budgets, thresholds), models.yaml
data/           raw/ and processed/ (downloaded and split on first use; dev splits committed)
docs/           report.md (the write-up), architecture.png
experiments/    run_benchmark.py (A), run_flaw_experiment.py (B), run_ablation.py (C),
                run_all.py, analyze_results.py, progress.py
notebooks/      analysis.ipynb (runs analyze_results.py and shows its outputs)
results/        tables/ (every result row and summary), figures/, raw/ (logs, not committed)
src/agents/     profiler, feature_engineer, trainer, evaluator, lead, critic, explainer, reporter
src/baselines/  plain pipeline, AutoGluon, FLAML, single LLM
src/evaluation/ metrics.py (incl. the locked score_on_test), flaw_injection.py, stats_tests.py
src/graph/      workflow.py (LangGraph), runner.py, state.py, upload.py
src/llm/        client.py (Gemini, cache, retries, rate limit), prompts/
src/tools/      leakage_checks.py, fairness.py, ml_tools.py, sandbox.py
tests/          pytest suite (data split guard, critic checks, flaws, explainer, upload)
NOTES.md        every decision, frozen version and incident, in order
```

## Limitations

- The critic's checks were written knowing the five flaw types. Experiment B shows the checks work
  inside a full system on unseen datasets; it does not show that a critic finds problems nobody
  anticipated.
- AutoGluon and FLAML have no way to flag a problem, so they can only "catch" a flaw by not being
  harmed by it. The comparison measures outcomes, not equal opportunity.
- 15 small and medium binary-classification datasets and one LLM (Gemini 3.5 Flash-Lite). Large
  data, multiclass, regression or another model may behave differently.
- With 15 datasets, clean-data differences below about 0.005 ROC-AUC are not detectable.
- Two bugs were found after the main runs and fixed, with the affected runs redone; see
  NOTES.md (Phase 9).

## Data honesty

- All datasets are public OpenML datasets, listed with their IDs in `configs/datasets.yaml`. No
  personal or private data is used.
- The 3 development datasets were the only ones used for building and tuning. The 15 final
  datasets were used once, for the final runs, after the system was frozen (NOTES.md, system v1).
- Every split keeps a locked test set that only `score_on_test()` reads; a test fails if any other
  code opens a test file.
- The planted flaws are synthetic and reproducible from the seed (`src/evaluation/flaw_injection.py`).
- Crashes and failed runs are recorded, not removed. Runs that failed only because the LLM API was
  unavailable were rerun, never saved as results.
- Negative and mixed results are reported in `docs/report.md`.
