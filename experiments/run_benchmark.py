"""Experiment A (clean data) and the shared engine for Experiment B (planted flaws).

    python experiments/run_benchmark.py --set final --workers 3
    python experiments/run_benchmark.py --set final --datasets kc1 pc1 --systems flaml
    python experiments/run_flaw_experiment.py ...           (same engine with --flaws)

Resumable: finished runs are skipped. Runs where the LLM API failed are retried next time.
Runs execute in parallel worker processes (one run per process, each seeded on its own, so the
results do not depend on the number of workers). Progress goes to results/raw/run.log.
"""
import os

# Each worker is one single-threaded run. Without this, every process reserves buffers for all
# 28 threads of the math libraries (~2 GB of committed memory each), and many parallel runs
# exhaust Windows' memory limit. Set before numpy is imported; worker processes inherit it.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # lets "src" be imported when run as a script

import pandas as pd
import yaml

from src.evaluation.flaw_injection import (FLAWS, flawed_name, load_record,
                                           make_flawed_splits)
from src.evaluation.metrics import flaw_caught
from src.utils.data import load_dataset, make_splits, splits_exist
from src.utils.helpers import RESULTS_FILE, write_result

SYSTEM_NAMES = ["plain_pipeline", "flaml", "single_llm", "agents_no_critic", "agents_with_critic"]
EXTRA_NAMES = ["autogluon"]                       # system 1: separate environment, run with --systems
ABLATION_NAMES = ["agents_no_features"]          # Experiment C (run_ablation.py)
BUDGET_SYSTEMS = {"flaml", "autogluon"}
LLM_SYSTEMS = {"single_llm", "agents_no_critic", "agents_with_critic", "agents_no_features"}           # time-budget tools: fixed CPU share, own pool
LOG_FILE = ROOT / "results" / "raw" / "run.log"
PLAN_FILE = ROOT / "results" / "raw" / "planned_runs.json"
TABLES = ROOT / "results" / "tables"


def log(msg: str) -> None:
    line = f"{datetime.now():%H:%M:%S}  {msg}"
    print(line, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _system_fn(system: str):
    """Imported inside the worker, so each process loads only what it needs."""
    if system == "plain_pipeline":
        from src.baselines.fixed_pipeline import run_plain_pipeline
        return run_plain_pipeline
    if system == "flaml":
        from src.baselines.flaml_run import run_flaml
        return run_flaml
    if system == "autogluon":
        from src.baselines.autogluon_run import run_autogluon
        return run_autogluon
    if system == "single_llm":
        from src.baselines.single_llm_run import run_single_llm
        return lambda name, seed: run_single_llm(name, seed, save=False)
    from src.graph.runner import (run_agents_no_critic, run_agents_no_features,
                                  run_agents_with_critic)
    return {"agents_no_critic": run_agents_no_critic,
            "agents_with_critic": run_agents_with_critic,
            "agents_no_features": run_agents_no_features}[system]


def run_job(system: str, dataset: str, seed: int) -> dict:
    """One run in its own process. A crash is returned as a row, never hidden."""
    import warnings
    warnings.filterwarnings("ignore")
    from src.utils.cost_tracker import CostTracker
    t0 = time.time()
    tracker = CostTracker()
    try:
        row = _system_fn(system)(dataset, seed)
    except Exception as e:
        row = {"system": system, "dataset": dataset, "seed": seed,
               "crashed": True, "error": f"{type(e).__name__}: {e}"}
    for key, value in tracker.summary().items():
        row.setdefault(key, value)
    row.setdefault("time_s", round(time.time() - t0, 1))
    return row


def load_results() -> list:
    if not RESULTS_FILE.exists():
        return []
    rows = []
    with open(RESULTS_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def latest_rows() -> pd.DataFrame:
    """One row per run_id (the last one written wins, so a rerun replaces a failed run)."""
    rows = load_results()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates("run_id", keep="last").reset_index(drop=True)


def done_run_ids() -> set:
    df = latest_rows()
    if df.empty:
        return set()
    if "llm_failed" not in df:
        return set(df["run_id"])
    failed = df["llm_failed"].fillna(False).astype(bool)
    return set(df.loc[~failed, "run_id"])


def run_id(system: str, base: str, seed: int, flaw: str) -> str:
    name = base if flaw == "none" else flawed_name(base, flaw)
    return f"{system}|{name}|{seed}|{flaw}"


def prepare(base: str, seed: int, flaw: str) -> str:
    """Make the clean splits (once) and, for Experiment B, the flawed copy. Returns the dataset name."""
    if not splits_exist(base, seed):
        make_splits(load_dataset(base), base, seed)
    if flaw == "none":
        return base
    name = flawed_name(base, flaw)
    if not splits_exist(name, seed):
        make_flawed_splits(base, flaw, seed)
    return name


def export_tables() -> None:
    """Rebuild the CSV tables from results/raw/results.jsonl (flaw scoring happens here)."""
    df = latest_rows()
    if df.empty:
        return
    TABLES.mkdir(parents=True, exist_ok=True)
    for col, default in (("set", "dev"), ("flaw", "none"), ("base_dataset", None)):
        if col not in df:
            df[col] = None
        df[col] = df[col].fillna(default) if default else df[col]
    df["base_dataset"] = df["base_dataset"].fillna(df["dataset"])
    df["crashed"] = df["crashed"].fillna(False).astype(bool)

    dev = df[(df["set"] == "dev") & (df["flaw"] == "none")]
    dev.drop(columns=["set", "base_dataset"]).dropna(axis=1, how="all").to_csv(
        TABLES / "baselines.csv", index=False)

    final = df[df["set"] == "final"]
    clean = final[final["flaw"] == "none"]
    if not clean.empty:
        clean.to_csv(TABLES / "benchmark_final.csv", index=False)

    flawed = final[final["flaw"] != "none"].copy()
    if not flawed.empty:
        flawed = flawed.astype(object).where(flawed.notna(), None)   # NaN -> None for scoring
        ref = {(r["system"], r["base_dataset"], r["seed"]): r["test_score"]
               for r in clean.to_dict("records") if not r["crashed"]}
        flawed["clean_test_score"] = [ref.get((r["system"], r["base_dataset"], r["seed"]))
                                      for r in flawed.to_dict("records")]
        flawed["flaw_caught"] = [
            flaw_caught(r, load_record(r["dataset"], r["seed"]), r["clean_test_score"])
            for r in flawed.to_dict("records")]
        flawed.to_csv(TABLES / "flaws.csv", index=False)


def update_plan(experiment: str, counts: dict) -> None:
    plan = json.loads(PLAN_FILE.read_text()) if PLAN_FILE.exists() else {}
    plan.setdefault(experiment, {}).update(counts)
    PLAN_FILE.write_text(json.dumps(plan, indent=2))


# System 5 last, so it can reuse system 4's identical training steps (see src/agents/trainer.py).
ORDER = {"agents_no_critic": 0, "single_llm": 1, "flaml": 2, "autogluon": 2, "plain_pipeline": 3,
         "agents_with_critic": 4, "agents_no_features": 5}
FLAML_WORKERS = 3      # FLAML/AutoGluon have a time budget: fixed CPU share (3 runs x 4 threads)


def main(argv=None, default_flaws=("none",), default_systems=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="final", choices=["dev", "final"])
    ap.add_argument("--systems", nargs="+", default=default_systems or SYSTEM_NAMES,
                    choices=SYSTEM_NAMES + EXTRA_NAMES + ABLATION_NAMES)
    ap.add_argument("--datasets", nargs="+", default=None, help="only these datasets")
    ap.add_argument("--flaws", nargs="+", default=list(default_flaws), choices=["none", *FLAWS])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--workers", type=int, default=10, help="parallel runs of the other systems")
    ap.add_argument("--budget-workers", type=int, default=FLAML_WORKERS,
                    help="parallel FLAML/AutoGluon runs (4 threads each)")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many NEW runs")
    ap.add_argument("--max-llm-failures", type=int, default=3,
                    help="stop when this many runs in a row hit LLM API failures")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(ROOT / "configs" / "experiment.yaml"))
    seeds = args.seeds or cfg["seeds"]
    ds_cfg = yaml.safe_load(open(ROOT / "configs" / "datasets.yaml"))
    entries = ds_cfg[args.set] or []
    flaw_run = args.flaws != ["none"]
    allowed = set(ds_cfg.get("flaw_datasets") or []) if flaw_run else None
    bases = [e["name"] for e in entries
             if (args.datasets is None or e["name"] in args.datasets)
             and (not allowed or e["name"] in allowed)]

    jobs = [(system, base, seed, flaw)
            for flaw in args.flaws for base in bases for seed in seeds for system in args.systems]
    jobs.sort(key=lambda j: ORDER[j[0]])
    experiment = "B flaws" if flaw_run else ("A final" if args.set == "final" else "dev")
    if set(args.systems) <= set(ABLATION_NAMES):
        experiment = "C ablation"
    planned = {}
    for system, *_ in jobs:
        planned[system] = planned.get(system, 0) + 1
    update_plan(experiment, planned)

    done = done_run_ids()
    todo = [j for j in jobs if run_id(*j) not in done]
    if args.limit is not None:
        todo = todo[:args.limit]
    log(f"=== {experiment}: {len(jobs)} runs selected on {len(bases)} datasets, "
        f"{len(jobs) - len(todo)} already done, {len(todo)} to run "
        f"({args.workers} parallel + up to {args.budget_workers} FLAML/AutoGluon) ===")
    if not todo:
        export_tables()
        return

    # data first, in this process (downloads and splits are shared by the workers)
    prepared = {}
    for _, base, seed, flaw in todo:
        if (base, seed, flaw) not in prepared:
            prepared[(base, seed, flaw)] = prepare(base, seed, flaw)

    llm_fail_streak, n_done = 0, 0
    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, max_tasks_per_child=1) as pool,          ProcessPoolExecutor(max_workers=args.budget_workers, mp_context=ctx, max_tasks_per_child=1) as fpool:
        futures = {}
        for system, base, seed, flaw in todo:
            ex = fpool if system in BUDGET_SYSTEMS else pool
            futures[ex.submit(run_job, system, prepared[(base, seed, flaw)], seed)] =                 (system, base, seed, flaw)
        for fut in as_completed(futures):
            system, base, seed, flaw = futures[fut]
            name = prepared[(base, seed, flaw)]
            try:
                row = fut.result()
            except Exception as e:                   # the worker process died (memory, killed):
                # an infrastructure failure, not a result of the system. Nothing is saved, and
                # since the pool is now broken, stop; rerunning the command picks the run up again.
                log(f"STOPPING: worker process died ({type(e).__name__}: {str(e)[:120]}). "
                    "Nothing was saved for it; rerun the same command to continue.")
                for f in futures:
                    f.cancel()
                break
            row.update(run_id=run_id(system, base, seed, flaw), system=system, dataset=name,
                       base_dataset=base, seed=seed, flaw=flaw, set=args.set)
            write_result(row)
            n_done += 1
            if row.get("crashed"):
                status = f"CRASHED: {str(row.get('error'))[:120]}"
            else:
                status = (f"val {row.get('val_score')}  test {row.get('test_score')}  "
                          f"final flags {row.get('flags_raised') or []}")
                drops = [c for cols in (row.get("critic_drops") or []) for c in cols]
                if drops:
                    status += f"  critic dropped {drops}"
                if row.get("critic_sendbacks"):
                    status += f"  send-backs {row['critic_sendbacks']}"
                if row.get("reused_training_s"):
                    status += f"  (reused {row['reused_training_s']:.0f}s of training)"
            log(f"[{n_done}/{len(todo)}] {row['run_id']}  {row.get('time_s') or 0:.0f}s  {status}")

            if system in LLM_SYSTEMS:            # only runs that use Gemini count for the quota stop
                llm_fail_streak = llm_fail_streak + 1 if row.get("llm_failed") else 0
            if llm_fail_streak >= args.max_llm_failures:
                log(f"STOPPING: {llm_fail_streak} runs in a row hit LLM API failures "
                    "(quota?). Finished runs are saved; rerun the same command later.")
                for f in futures:
                    f.cancel()
                break
            if n_done % 5 == 0:
                export_tables()

    export_tables()
    log(f"=== {experiment}: finished {n_done} runs ===")


if __name__ == "__main__":
    main()
