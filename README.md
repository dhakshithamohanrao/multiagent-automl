# Trustworthy multi-agent AutoML: does a critic agent help?

**[Open the live demo](https://multiagent-automl-lygan2pfkh34ujjptxor8p.streamlit.app)** (saved runs, no sign-up)
· [Full report](docs/report.md) · [Step-by-step guide](#try-it-yourself-step-by-step)

You give it a table. A team of LLM agents runs the whole classification pipeline (profiling,
column clean-up, training and tuning four models, comparing them) and **recommends the model to
use**. A **critic agent** checks the team's work for data leaks, ID columns, duplicate rows, class
imbalance and time-order problems before the result is accepted, so a great-looking score is also
an honest one.

This repository compares that system with AutoGluon, FLAML and a single LLM writing code, on 15
public datasets with and without planted flaws, and reports what it found, including where it
fails.

![The demo: a saved run where the critic caught a planted leak](docs/screenshots/1_overview.png)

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
| 5 without feature creation (C) | 0.930 | 96% | 10 | 0.022 | 206 s |

![Flaws caught](results/figures/fig1_flaw_catch_rates.png)

What the results say, in short:

- The gain comes from the critic, not from having several agents: system 4 (same team, no critic)
  misses every duplicate flaw, 37 of 45 time flaws and 42 of 45 leaks.
- The critic's 10 misses are all planted leaks that scored just under its 0.97 detection threshold,
  9 of them on imbalanced datasets. A fixed threshold is the wrong test for rare classes.
- Switching off feature creation (the lead may no longer add ratio and difference columns) changes
  nothing for trust and saves 35% of the run time.

## What one run gives you

Every run ends with a **recommended model** and the evidence for trusting it (or not):

| Part of the result | What it tells you |
|---|---|
| **Recommended model** | The best of logistic regression, random forest, XGBoost and LightGBM on the validation split (highest ROC-AUC), after tuning. |
| **Trust verdict** | Green: passed every critic check, or passed after the critic's fix. Orange: a problem was found that dropping columns cannot fix. Red (saved examples only): a planted flaw was missed. |
| **Reported score vs. score on unseen data** | ROC-AUC on validation (what the system tells you) and on a locked test split read once at the end. A small gap means the reported score was honest. |
| **Critic checks** | Each check marked Passed, Fixed (with the dropped columns) or Flagged. |
| **Models** | All four models with ROC-AUC, F1, balanced accuracy and rare-class recall. |
| **Data and decisions** | The data profile, the columns dropped and why, and each decision of the lead agent. |
| **Explanation** | Which columns drive the predictions, and in which direction. |
| **Report** | Everything above as a markdown file to download. |

![Models compared, with the recommended model](docs/screenshots/3_models.png)

### Recorded example: the sample file

`app/demo/sample_diabetes_with_leak.csv` is 150 patients from the public
[Pima diabetes](https://www.openml.org/d/37) data, with one planted leak column, `followup_score`,
that secretly encodes the answer. Recorded run (full output: [report](docs/example_run/report.md),
[result row](docs/example_run/result.json)):

```
Predicted class (1): target = 1 (diabetes)
Recommended model:   Random forest
Critic:              dropped followup_score (single_feature_leakage, the column alone scores 1.0)
                     sent the work back once, then approved
Reported score:      0.747 ROC-AUC (validation, 30 rows)
Score on unseen data: 0.876 ROC-AUC (locked test, 30 rows)
Top features:        plas (blood sugar) 26%, mass (BMI) 21%, plas_minus_mass 21%,
                     plas_minus_age 10%, age 9%; higher values push towards diabetes
Run time:            110 s, 5 LLM calls
```

Without the critic, `followup_score` would have given a near-perfect score that means nothing.
With only 30 rows each for validation and test, the two scores are noisy; on real data use a few
hundred rows or more.

## Try it yourself, step by step

### 1. What you need

- **Python 3.11 or 3.12** ([python.org](https://www.python.org/downloads/)) and **Git**.
- About 2 GB of disk space for the libraries.
- To run the agents on your own data: a **Gemini API key** (step 5). The saved examples need no key.

### 2. Get the code

```
git clone https://github.com/dhakshithamohanrao/multiagent-automl.git
cd multiagent-automl
```

### 3. Create an environment and install

Windows (PowerShell):

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

macOS or Linux:

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

For the exact library versions used in the experiments, install `requirements.lock.txt` instead.
The commands below are written for Windows; on macOS or Linux use `.venv/bin/python` instead of
`.venv\Scripts\python`.

### 4. Open the demo (no key needed)

```
.venv\Scripts\python -m streamlit run app/streamlit_app.py
```

Your browser opens at http://localhost:8501. In **Examples**, the four buttons show saved runs from
the final experiments: a planted leak the critic caught, one it missed (an honest failure), a
time-order problem, and a public dataset with real duplicate rows. Nothing is computed, nothing
costs anything.

### 5. Add a Gemini API key

1. Create a key at [Google AI Studio](https://aistudio.google.com/apikey) (sign in with a Google
   account, then "Create API key").
2. Copy `.env.example` to a new file named `.env` in the project folder and put your key in it:

   ```
   LLM_API_KEY=your-key-here
   ```

3. Restart the demo. `.env` is listed in `.gitignore`, so the key never goes to GitHub. Never paste
   it into a file that is committed.

A run uses 5-10 LLM calls (Gemini 3.5 Flash-Lite), a fraction of a cent on a paid key. The free
tier has a daily limit of roughly 200 runs.

### 6. Run on the sample file

In the sidebar choose **Run on my CSV**, switch on **Use the sample file**, keep `target` as the
target column and click **Run the agent team**. After 2-4 minutes you get the recommended model,
the critic's checks (it should drop `followup_score`) and the report.

![The upload page with the sample file](docs/screenshots/5_upload.png)

### 7. Run on your own CSV

Your file needs:

- **One target column with exactly two values** (yes/no, 0/1, churn/stay, ...). This is binary
  classification only; multiclass and regression are not supported.
- **100 to 50,000 rows**, at most 200 feature columns, and at least 10 rows of the rarer class.
- No empty values in the target column. Empty values elsewhere are fine.
- Comma- or semicolon-separated text. The demo detects the separator and the encoding.

Upload the file, pick the target column and check the green "Ready to run" line: it says which
class the model will predict (the rarer one; on a tie, the one that sorts last, e.g. 1 or "yes").
All scores and the explanation refer to that class. Then click **Run the agent team**.

**What is sent to Gemini:** column names and summary numbers (row count, missing rates, class
balance, model scores, the critic's findings, feature shares). The rows themselves are not sent.
Still, only upload data you are allowed to share with Google under its terms for your key.

### 8. Read and use the result

- **Use the recommended model type** with the columns that were kept (the **Data and decisions**
  tab lists every dropped column and why). The demo reports which model to use and how well it
  scores; it does not export a trained model file.
- **Orange verdict** (a flag that could not be fixed): read the flag on the **Critic checks** tab.
  Duplicate rows between training and checking data, for example, make the reported score too
  optimistic; remove the duplicates and run again.
- **Large gap** between the reported and the unseen score: the reported score was too optimistic.
  On small files some gap in either direction is normal noise.

### 9. Reproduce the experiments

```
.venv\Scripts\python experiments/analyze_results.py
```

rebuilds every table, statistical test and figure in `results/` from the committed result files,
in about 10 seconds (checked on a fresh clone: identical output). To rerun the experiments
themselves:

```
.venv\Scripts\python experiments/run_all.py --skip-autogluon   # Experiments A, B and C
.venv\Scripts\python experiments/progress.py --watch           # live progress table
```

The full rerun is 1,890 runs: most of a day on a 20-core PC with 10 runs in parallel, and a few
thousand LLM calls, which is more than Gemini's free daily quota (the runs resume where they
stopped). Datasets download from OpenML on first use. AutoGluon runs in its own environment
(`.venv-ag`, `requirements-autogluon.lock.txt`).

### 10. Run the tests

```
.venv\Scripts\python -m pytest -q
```

54 tests: the locked test split, every critic check (flag and no-flag cases), the planted flaws,
the explainer's number check and the upload checks.

### Troubleshooting

| Problem | Fix |
|---|---|
| "No API key found" | Create `.env` as in step 5 and restart the demo. |
| The run fails with a quota or 429 error | The daily free limit is used up. Wait until it resets (midnight Pacific time) or use a paid key. |
| "The target must have exactly 2 classes" | Pick the right target column, or merge classes into two before uploading. |
| "Only N rows" or "The rarer class has only N rows" | Use a larger file: at least 100 rows and 10 of the rarer class. |
| "Port 8501 is already in use" | Another demo is running. Close it, or add `--server.port 8502`. |
| The browser does not open | Open http://localhost:8501 yourself. |

## Folder tree

```
app/            streamlit_app.py (the demo), demo/ (saved example runs, sample CSV)
configs/        datasets.yaml, experiment.yaml (seeds, budgets, thresholds), models.yaml
data/           raw/ and processed/ (downloaded and split on first use; dev splits committed)
docs/           report.md (the write-up), architecture.png, screenshots/, example_run/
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
PROGRESS_LOG.md the project diary, phase by phase
```

## How the project was built

Ten phases, each committed and noted in [NOTES.md](NOTES.md):

| Phase | What was built |
|---|---|
| 0-1 | Project skeleton, config, locked train/validation/test splits, metrics, plain pipeline |
| 2-3 | AutoGluon and FLAML baselines; Gemini client with cache and retries; single-LLM baseline |
| 4-5 | Agent graph in LangGraph (profiler, feature engineer, trainer, evaluator) and the lead agent |
| 6 | The critic: unit-tested checks, send-back loop, thresholds tuned on 3 development datasets |
| 7 | Explainer (SHAP plus checked LLM text) and reporter; system frozen as v1 |
| 8 | 15 final datasets, planted flaws, 1,890 final runs |
| 9 | Statistics, figures, failure analysis, two bugs found and fixed, [report](docs/report.md) |
| 10 | Demo, README, architecture diagram, fresh-clone test, v1.0; hosted demo |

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
