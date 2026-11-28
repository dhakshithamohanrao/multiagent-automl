"""Systems 4 and 5: runs the LangGraph team and returns one result row.

System 4 = agents_no_critic (lead on, critic off).
System 5 = agents_with_critic (identical, critic on).
"""
from src.agents.feature_engineer import select_xy
from src.evaluation.metrics import score_on_test
from src.graph.workflow import RUN_CONFIG, build_graph
from src.llm.client import get_stats, reset_stats
from src.utils.cost_tracker import CostTracker
from src.utils.data import ROOT, TARGET_COL
from src.utils.seeds import set_seed
from src.agents.explainer import run_explainer
from src.agents.reporter import run_reporter
from src.evaluation.flaw_injection import load_record
from src.agents import trainer as trainer_module

PROFILER_USES_LLM = False    # set True if you want the LLM profiler summary in benchmark runs
EXPLAINER_USES_LLM = True    # runs after test scoring, so it never changes a score; falls back to a template


def _initial_state(name: str, seed: int) -> dict:
    base = ROOT / "data" / "processed" / f"{name}_seed{seed}"
    return {
        "dataset_name": name,
        "goal": "predict the target column",
        "target": TARGET_COL,
        "seed": seed,
        "train_path": f"{base}_train.csv",
        "val_path": f"{base}_val.csv",
        # a time-ordered dataset names its date column (Experiment B "time" flaw)
        **({"time_column": tc} if (tc := load_record(name, seed).get("time_column")) else {}),
    }


def _run(system: str, name: str, seed: int, use_critic: bool, disabled: tuple = ()) -> dict:
    tracker = CostTracker()
    reset_stats()
    trainer_module.REUSED_SECONDS[0] = 0.0
    row = {"system": system, "dataset": name, "seed": seed}
    try:
        set_seed(seed)
        graph = build_graph(profiler_llm=PROFILER_USES_LLM, use_lead=True, use_critic=use_critic,
                            disabled_agents=tuple(a for a in disabled if a != "explainer"))
        out = graph.invoke(_initial_state(name, seed), RUN_CONFIG)

        best = out["best_model"]
        model = out["models"][best]
        val_auc = out["results"][best]["val_roc_auc"]

        def predict_fn(X_test):
            df = X_test.copy()
            df[out["target"]] = 0
            X, _ = select_xy(df, out["features"], out["target"], out.get("extra_features"))
            return model.predict_proba(X)[:, 1]

        test = score_on_test(name, seed, predict_fn)

        out["test_score"] = round(test["roc_auc"], 4)
        if "explainer" not in disabled:
            out = run_explainer(out, use_llm=EXPLAINER_USES_LLM)
        out = run_reporter(out)
        report_dir = ROOT / "results" / "raw" / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / f"{system}_{name}_seed{seed}.md").write_text(out["report"], encoding="utf-8")

        decisions = out.get("decisions", [])
        row.update(
            best_model=best,
            val_score=round(val_auc, 4),
            test_score=round(test["roc_auc"], 4),
            score_drop=round(val_auc - test["roc_auc"], 4),
            test_f1=round(test["f1"], 4),
            test_balanced_accuracy=round(test["balanced_accuracy"], 4),
            test_rare_class_recall=round(test["rare_class_recall"], 4),
            lead_actions=[d["action"] for d in decisions if d.get("source") != "critic"],
            lead_sources=[d.get("source") for d in decisions if d.get("source") != "critic"],
            lead_fallbacks=sum(d.get("source") == "fallback" for d in decisions),
            dropped=out.get("dropped", {}),
        )
        if use_critic:
            row.update(
                flags_raised=[f["check"] for f in out.get("critic_flags", [])],   # flags of the final pass
                critic_drops=[d["columns"] for d in decisions if d.get("source") == "critic"],
                critic_sendbacks=out.get("critic_loops", 0),
                critic_source=(out.get("critic_verdict") or {}).get("source"),
            )
    except Exception as e:
        import traceback; traceback.print_exc()
        row.update(crashed=True, error=f"{type(e).__name__}: {e}")

    s = get_stats()
    tracker.llm_calls, tracker.tokens = s["calls"], s["tokens"]
    if s.get("failures"):          # API outage or quota: agents fell back, so the run is not valid
        row.update(crashed=True, llm_failed=True,
                   error=f"{s['failures']} LLM call(s) failed (quota or outage); rerun this run")
    row.update(tracker.summary())
    reused = round(trainer_module.REUSED_SECONDS[0], 2)
    if reused:            # report the real cost: add the training time that was reused from the cache
        row["time_s"] = round(row["time_s"] + reused, 2)
    row["reused_training_s"] = reused
    return row


def run_agents_no_critic(name: str, seed: int) -> dict:
    return _run("agents_no_critic", name, seed, use_critic=False)


def run_agents_with_critic(name: str, seed: int) -> dict:
    return _run("agents_with_critic", name, seed, use_critic=True)


def run_agents_no_features(name: str, seed: int) -> dict:
    """Experiment C: system 5 without the extra-feature agent."""
    return _run("agents_no_features", name, seed, use_critic=True, disabled=("feature_engineer",))


if __name__ == "__main__":
    print(run_agents_with_critic("credit-g", 0))