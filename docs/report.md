# Does a critic agent make AutoML more trustworthy?

Phase 9 report: analysis of the final experiments. Every number here is produced by
`experiments/analyze_results.py` from `results/tables/benchmark_final.csv` and
`results/tables/flaws.csv`; the notebook `notebooks/analysis.ipynb` runs the same script.

## Question

Does adding a critic agent make automatically built models more trustworthy than AutoGluon, FLAML
or a single LLM writing code? Trustworthy means two measurable things:

1. **Fewer silent mistakes**: a planted data flaw (leak, ID column, duplicates, imbalance,
   time order) is either flagged, removed or made harmless, rather than passed through unnoticed.
2. **A smaller score gap**: the validation score the system reports is close to the score on
   truly unseen test data (`score_drop = validation ROC-AUC - test ROC-AUC`).

## Answer

**Yes, with a clear margin on flawed data and no cost in accuracy on clean data.** The multi-agent
system with the critic caught 96% of planted flaws (215 of 225 runs) against 17-27% for
AutoGluon, FLAML and the single LLM and 44% for the same agents without the critic, and its reported
score was on average 0.022 ROC-AUC above the unseen score against 0.066-0.074 for the tools
(Table 2, Figure 1, Figure 2; Friedman p < 10^-5 on both measures). On clean data all systems are
statistically tied (mean test ROC-AUC 0.929-0.935, Friedman p = 0.23), so the critic's value is
catching problems, not scoring higher, and it costs about 10x the run time of AutoGluon.

## Setup (short)

| | |
|---|---|
| Datasets | 15 OpenML binary classification sets (583-11,055 rows), never used for tuning |
| Seeds | 3 per dataset (0, 1, 2); seeds are averaged inside a dataset before any test |
| Experiment A | clean data: 7 systems x 15 datasets x 3 seeds = 315 runs |
| Experiment B | 5 planted flaws x 15 datasets x 3 seeds, for every system = 1,575 runs |
| Experiment C | system 5 without feature creation (the lead may not choose `add_features`; the feature engineer's basic column clean-up still runs), on A and B (included above) |
| LLM | Gemini 3.5 Flash-Lite, temperature 0, same model for every LLM system |
| Budget | 120 s for FLAML and AutoGluon; the agents' lead has 4 decisions, the critic 3 send-backs |
| Scoring | the locked test split is read only by `score_on_test()` |

Systems: plain pipeline (reference, fixed models, no search), 1 AutoGluon (medium_quality),
2 FLAML, 3 single LLM writing a full script, 4 agent team without critic, 5 agent team with critic,
and the Experiment C variant.

## Results

### Table 1: clean data (Experiment A)

Mean over 15 datasets, 95% bootstrap confidence interval over datasets.

| System | Test ROC-AUC | Score drop | Time / run | LLM calls | Crashes | Runs flagged by critic |
|---|---|---|---|---|---|---|
| Plain pipeline (ref.) | 0.929 [0.889, 0.965] | 0.006 [0.001, 0.013] | 2 s | 0 | 0 | - |
| 1 AutoGluon | 0.935 [0.897, 0.968] | 0.000 [-0.005, 0.006] | 29 s | 0 | 0 | - |
| 2 FLAML | 0.931 [0.889, 0.967] | -0.001 [-0.006, 0.005] | 120 s | 0 | 0 | - |
| 3 Single LLM | 0.930 [0.891, 0.964] | -0.002 [-0.006, 0.001] | 26 s | 1.0 | 0 | - |
| 4 Agents, no critic | 0.932 [0.892, 0.966] | 0.006 [0.001, 0.013] | 320 s | 3.5 | 0 | - |
| **5 Agents + critic** | 0.932 [0.892, 0.967] | 0.006 [0.000, 0.012] | 315 s | 1.7 | 0 | 9 of 45 |
| 5 without feature creation (C) | 0.930 [0.888, 0.966] | 0.007 [0.001, 0.014] | 206 s | 2.9 | 0 | 10 of 45 |

### Table 2: planted flaws (Experiments B and C)

225 runs per system. Catch rate and score drop: mean over the 75 dataset x flaw blocks, 95%
bootstrap CI. A silent mistake is a run where the flaw was not caught.

| System | Flaws caught | Silent mistakes | Score drop | Median drop |
|---|---|---|---|---|
| Plain pipeline (ref.) | 18% [10, 26] | 185 | 0.083 [0.059, 0.108] | 0.027 |
| 1 AutoGluon | 17% [10, 25] | 187 | 0.074 [0.051, 0.097] | 0.036 |
| 2 FLAML | 20% [13, 29] | 179 | 0.066 [0.041, 0.091] | 0.019 |
| 3 Single LLM | 27% [18, 37] | 164 | 0.062 [0.036, 0.090] | 0.003 |
| 4 Agents, no critic | 44% [33, 55] | 127 | 0.057 [0.036, 0.079] | 0.010 |
| **5 Agents + critic** | **96% [91, 99]** | **10** | **0.022 [0.012, 0.035]** | 0.003 |
| 5 without feature creation (C) | 96% [91, 99] | 10 | 0.022 [0.012, 0.034] | 0.003 |

Flaws caught per flaw type (out of 45 runs each):

| System | leak | id | duplicates | imbalance | time |
|---|---|---|---|---|---|
| Plain pipeline (ref.) | 3 | 20 | 0 | 17 | 0 |
| 1 AutoGluon | 3 | 21 | 0 | 14 | 0 |
| 2 FLAML | 5 | 23 | 0 | 18 | 0 |
| 3 Single LLM | 1 | 44 | 0 | 16 | 0 |
| 4 Agents, no critic | 3 | 42 | 0 | 45 | 8 |
| **5 Agents + critic** | **35** | **45** | **45** | **45** | **45** |
| 5 without feature creation (C) | 35 | 45 | 45 | 45 | 45 |

![Flaw catch rates](../results/figures/fig1_flaw_catch_rates.png)

![Score drop on flawed data](../results/figures/fig2_score_drop_boxplot.png)

![Accuracy against cost](../results/figures/fig3_accuracy_vs_cost.png)

### Statistical tests

Blocks are datasets (clean data, n = 15) or dataset x flaw pairs (flawed data, n = 75); seeds are
averaged inside a block. Friedman compares the reference and systems 1-5; Wilcoxon signed-rank
tests the key pairs. Full table: `results/tables/stats_tests.csv`.

| Test | Data | Metric | Systems | n | p-value | Mean difference |
|---|---|---|---|---|---|---|
| Friedman | clean | test ROC-AUC | ref. + 1-5 | 15 | 0.23 | - |
| Friedman | flaws | caught | ref. + 1-5 | 75 | 2.5e-45 | - |
| Friedman | flaws | score drop | ref. + 1-5 | 75 | 6.8e-06 | - |
| Wilcoxon | clean | test ROC-AUC | 5 vs 4 | 15 (4 untied) | 0.47 | +0.0001 |
| Wilcoxon | flaws | caught | 5 vs 4 | 75 | 5.4e-10 | +0.52 |
| Wilcoxon | flaws | score drop | 5 vs 4 | 75 | 3.5e-04 | -0.035 |
| Wilcoxon | clean | test ROC-AUC | 5 vs FLAML | 15 | 0.83 | +0.0008 |
| Wilcoxon | clean | score drop | 5 vs FLAML | 15 | 0.013 | +0.007 |
| Wilcoxon | flaws | caught | 5 vs FLAML | 75 | 1.8e-13 | +0.75 |
| Wilcoxon | flaws | score drop | 5 vs FLAML | 75 | 3.5e-03 | -0.044 |
| Wilcoxon | clean | test ROC-AUC | 5 vs C | 15 | 0.16 | +0.002 |
| Wilcoxon | flaws | caught | 5 vs C | 75 | 1.0 (no differences) | 0 |
| Wilcoxon | flaws | score drop | 5 vs C | 75 | 0.90 | +0.0004 |

**A note about limited power.** With 15 datasets, a clean-data difference smaller than about
0.005 ROC-AUC cannot be told apart from noise, so "tied on clean data" means "no difference this
study can detect", not "proven equal". On clean data systems 4 and 5 differ on only 4 of 15
datasets, because the critic rarely changes anything on clean data. The flawed-data tests have
75 blocks and very large effects, so they are not power-limited. The p-values above are not
corrected for multiple testing. With a Bonferroni correction for the 15 tests (threshold 0.0033),
the Friedman results, every catch-rate result and the 5 vs 4 score-drop result stay significant;
5 vs FLAML on score drop (p = 0.0035) and on the clean-data score drop (p = 0.013) do not.

### What the numbers say

- **The critic is the reason for the gain, not the agent team.** System 4 (same agents, no critic)
  catches imbalance as well as system 5, because the lead's `fix_imbalance` action handles it, but it
  misses every duplicate flaw, 37 of 45 time flaws and 42 of 45 leaks. Adding the critic takes
  silent mistakes from 127 to 10.
- **Leaks are what make reported scores dishonest.** The leak flaw causes most of the score drop
  for every system without the critic (mean drop 0.20-0.27). System 5's mean leak drop is 0.052,
  and most of that comes from the 10 missed leaks.
- **The tools catch ID columns and imbalance only by accident.** AutoGluon and FLAML "catch" an ID
  flaw when their model happens not to rely on it (test score within 0.02 of the clean run); they
  never flag anything, because they have no way to.
- **Experiment C: creating extra features does not matter for trust.** Without it, system 5 catches
  exactly the same flaws, has the same score drop and the same clean accuracy (p = 0.16), and runs
  35% faster (206 s against 315 s). Feature creation adds cost and no measurable value on these
  datasets.
- **Cost.** System 5 takes about 315 s per run against 29 s for AutoGluon and 120 s for FLAML, and
  uses a few thousand LLM tokens per run (well under one US cent on the paid tier).
- **On clean data, system 5's reported score is slightly optimistic.** Its score drop (0.006) is
  larger than FLAML's (-0.001, p = 0.013 uncorrected; not significant after Bonferroni). It picks the best of four tuned models on
  the validation set, which inflates the validation score a little. The effect is about a tenth of
  the leak effect, but it is real.

## Five failures read by hand

`results/tables/critic_failures.csv` lists every case: 10 misses and 9 flags on clean data.

1. **Leak missed on imbalanced data (pc1, seed 0).** The planted `account_score` column scored a
   cross-validated AUC of 0.918 in the critic's single-column check, under the 0.97 threshold. The
   lead then reported validation ROC-AUC 0.993; the test score was 0.716 (clean run: 0.901). pc1
   has 6.9% positives: with about 46 positive rows in training, a depth-3 tree on a noisy column
   cannot reach 0.97. **All 10 missed leaks scored 0.918-0.969; every caught leak scored >= 0.972.
   Nine of the ten are on datasets with 5-12% positives** (pc1, pc4, ozone, wilt). A fixed AUC
   threshold is the wrong test for imbalanced data; a rank-based or precision-recall criterion
   would likely catch these.
2. **Borderline miss (credit-approval, seed 0).** A balanced dataset (45% positives) where the leak
   scored 0.967, 0.003 under the threshold. The other two seeds scored 0.972-0.986 and were caught.
   The threshold was frozen before the final runs (system v1), so this stays a miss.
3. **"False alarm" that is not false (PhishingWebsites, all seeds).** The critic flagged
   `duplicate_overlap` on the clean data. The data really contains it: 57% of the validation rows
   also appear in training, because the original dataset has many identical rows. The flag is
   correct; calling it a false alarm would be wrong. The same holds for the other flagged clean
   runs: pc4 (8.6% overlap), spambase (11%) and pc1 (18%).
4. **Correct flag the system cannot act on (pc4 and pc1, clean).** For these flags the critic sent
   the work back 3 times, the maximum. Dropping columns cannot fix row duplication, so every
   send-back retrained the same models and the flag stayed. That costs time (up to 3 extra rounds)
   with no change in the result. A critic should only send back what the team can fix, and report
   the rest.
5. **Single LLM fails silently on the time flaw (wilt, seeds 0 and 2).** The generated script
   reported validation ROC-AUC 0.993, but its test predictions carried no ranking information at
   all (test ROC-AUC exactly 0.500). Nothing in the script checked its own test predictions, so the
   failure was silent: this is the failure mode the question is about. The agent systems are much
   less exposed to it, because they predict through the same tested code path in every run.

## Limitations

- **The critic's checks were written knowing the five flaw types.** Experiment B therefore tests
  whether the checks work in a full system on unseen datasets, not whether a critic finds unknown
  problems. Real data has flaws this study did not plant.
- **The tools have no way to flag a problem.** Their catch rate can only come from "avoiding"
  harm, so the comparison measures the outcome (silent mistake or not), not equal opportunity.
- **15 small to medium binary tasks and one LLM.** The results may not transfer to large data,
  multiclass or regression tasks, or a different model.
- **Cost figures are approximate.** Token counts exclude calls answered from the LLM cache (system
  5 reuses system 4's cached answers and trained models, see NOTES), and timings come from one PC
  running 10 runs in parallel.
- **Two problems were found and fixed after the main runs**, both recorded in NOTES.md: Experiment
  C's switch was being dropped by the graph (all 270 runs were redone), and 4 single-LLM runs that
  hit the API quota had been saved as crashes (redone). No other run was affected.
- **Runs were split across a quota pause.** The free Gemini daily quota ran out twice; the
  remaining runs used the paid tier with the same model, prompts and settings. Failed calls were
  never saved as results.

## What failed during the project

- **The critic seemed to loop forever** on the first laptop runs. It did not: every lead decision
  retrains all four models, and one dev run took 14 minutes. Fixed by caching identical training
  steps and using one thread per model with runs in parallel.
- **Memory crash during the final runs.** Each worker started 28 math-library threads; Windows ran
  out of commit memory and the process pool broke. Fixed by limiting threads to one per worker.
- **API quota.** The free Gemini quota covers about 200 runs a day; the last part of the
  experiments ran on the paid tier with the same model and settings.
- **Experiment C ran as a copy of system 5** because its switch was not declared in the graph
  state, and **4 quota failures were saved as crashes**. Both were found during the analysis,
  fixed with tests, and rerun (NOTES.md, Phase 9).

## Next steps

1. **Replace the fixed leak threshold** with one that adapts to class balance (for example a
   precision-recall based score, or a threshold relative to the best real feature). This targets
   all 10 misses.
2. **Send back only what can be fixed.** Duplicate and time flags cannot be fixed by dropping
   columns; the critic should report them once instead of spending up to 3 retraining rounds.
3. **Unknown flaws.** Test the critic on real datasets with documented problems it was not
   designed for, to measure how far the checks generalise.
4. **Drop or rethink feature creation** (`add_features`): it adds 35% run time without a measurable gain.
5. **More datasets and other task types** (multiclass, regression) to raise statistical power on
   clean data.

## Reproduce

```
python experiments/run_all.py          # Experiments A, B and C (needs a Gemini key in .env)
python experiments/analyze_results.py  # every table and figure in this report
```
