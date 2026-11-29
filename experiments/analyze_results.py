"""Phase 9: turn the final result tables into the analysis tables, statistical tests and figures.

    python experiments/analyze_results.py

Reads   results/tables/benchmark_final.csv (Experiment A, clean data)
        results/tables/flaws.csv           (Experiments B and C, planted flaws)
Writes  results/tables/summary_clean.csv, summary_flaws.csv, catch_rates.csv, stats_tests.csv,
        critic_failures.csv and results/figures/*.png
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.flaw_injection import FLAWS  # noqa: E402
from src.evaluation.stats_tests import bootstrap_ci, friedman, wilcoxon_pair  # noqa: E402

TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

# fixed order and fixed colour per system (validated categorical palette, light mode)
SYSTEMS = ["plain_pipeline", "autogluon", "flaml", "single_llm",
           "agents_no_critic", "agents_with_critic", "agents_no_features"]
LABELS = {"plain_pipeline": "Plain pipeline (reference)", "autogluon": "1 AutoGluon",
          "flaml": "2 FLAML", "single_llm": "3 Single LLM",
          "agents_no_critic": "4 Agents, no critic", "agents_with_critic": "5 Agents + critic",
          "agents_no_features": "5 without feature creation (C)"}
COLORS = {"plain_pipeline": "#2a78d6", "autogluon": "#eb6834", "flaml": "#1baf7a",
          "single_llm": "#eda100", "agents_no_critic": "#e87ba4",
          "agents_with_critic": "#008300", "agents_no_features": "#6250d6"}
MAIN = SYSTEMS[:6]                      # the blueprint comparison: reference + systems 1-5
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load():
    clean = pd.read_csv(TABLES / "benchmark_final.csv")
    flaws = pd.read_csv(TABLES / "flaws.csv")
    for df in (clean, flaws):
        df["crashed"] = df["crashed"].fillna(False).astype(str).eq("True")
    flaws["caught"] = flaws["flaw_caught"].astype(str).eq("True").astype(float)
    flaws["base"] = flaws["base_dataset"]
    clean["flagged"] = clean["flags_raised"].fillna("[]").ne("[]")
    return clean, flaws


def fmt_ci(m, lo, hi, digits=3):
    return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def summary_clean(clean):
    rows = []
    for s in SYSTEMS:
        d = clean[clean.system == s]
        per_ds = d.groupby("dataset")["test_score"].mean()        # bootstrap over datasets
        drop_ds = d.groupby("dataset")["score_drop"].mean()
        rows.append({"system": s, "label": LABELS[s], "runs": len(d),
                     "test_auc": fmt_ci(*bootstrap_ci(per_ds)),
                     "test_auc_mean": round(per_ds.mean(), 4),
                     "score_drop": fmt_ci(*bootstrap_ci(drop_ds)),
                     "score_drop_mean": round(drop_ds.mean(), 4),
                     "time_s": round(d["time_s"].mean(), 1),
                     "llm_calls": round(d["llm_calls"].mean(), 1),
                     "tokens": round(d["tokens"].mean()),
                     "crash_rate": round(d["crashed"].mean(), 3),
                     "runs_with_critic_flags": int(d["flagged"].sum())})
    return pd.DataFrame(rows)


def summary_flaws(flaws):
    rows, catch = [], []
    for s in SYSTEMS:
        d = flaws[flaws.system == s]
        blocks = d.groupby(["base", "flaw"])
        caught_b, drop_b = blocks["caught"].mean(), blocks["score_drop"].mean()
        rows.append({"system": s, "label": LABELS[s], "runs": len(d),
                     "catch_rate": fmt_ci(*bootstrap_ci(caught_b), digits=2),
                     "catch_rate_mean": round(d["caught"].mean(), 3),
                     "silent_mistakes": int((d["caught"] == 0).sum()),
                     "score_drop": fmt_ci(*bootstrap_ci(drop_b)),
                     "score_drop_mean": round(drop_b.mean(), 4),
                     "score_drop_median": round(d["score_drop"].median(), 4),
                     "time_s": round(d["time_s"].mean(), 1),
                     "crash_rate": round(d["crashed"].mean(), 3)})
        for f in FLAWS:
            x = d[d.flaw == f]
            catch.append({"system": s, "label": LABELS[s], "flaw": f, "caught": int(x["caught"].sum()),
                          "runs": len(x), "catch_rate": round(x["caught"].mean(), 3),
                          "score_drop_mean": round(x["score_drop"].mean(), 4)})
    return pd.DataFrame(rows), pd.DataFrame(catch)


def run_tests(clean, flaws):
    out = []
    dsb, flb = ["dataset"], ["base", "flaw"]
    out.append(friedman(clean, "test_score", dsb, MAIN))
    out.append(friedman(flaws, "caught", flb, MAIN))
    out.append(friedman(flaws, "score_drop", flb, MAIN))
    for a, b in [("agents_with_critic", "agents_no_critic"), ("agents_with_critic", "flaml"),
                 ("agents_with_critic", "agents_no_features")]:
        if not {a, b} <= set(flaws.system):          # only while a rerun is still in progress
            print(f"skipping {a} vs {b}: no flaw rows yet")
            continue
        out.append({**wilcoxon_pair(clean, "test_score", dsb, a, b), "data": "clean"})
        out.append({**wilcoxon_pair(clean, "score_drop", dsb, a, b), "data": "clean"})
        out.append({**wilcoxon_pair(flaws, "caught", flb, a, b), "data": "flaws"})
        out.append({**wilcoxon_pair(flaws, "score_drop", flb, a, b), "data": "flaws"})
    for r in out[:3]:
        r["data"] = "clean" if r["metric"] == "test_score" else "flaws"
        r["mean_ranks"] = json.dumps(r["mean_ranks"])
    df = pd.DataFrame(out)
    cols = ["test", "data", "metric", "systems", "n_blocks", "n_untied", "statistic", "p_value",
            "mean_diff", "median_diff", "mean_ranks"]
    return df[cols]


def critic_failures(clean, flaws):
    s5 = "agents_with_critic"
    miss = flaws[(flaws.system == s5) & (flaws.caught == 0)].assign(kind="miss (flaw not caught)")
    alarm = clean[(clean.system == s5) & clean.flagged].assign(kind="flag on clean data")
    cols = ["kind", "dataset", "seed", "flaw", "val_score", "test_score", "score_drop",
            "flags_raised", "critic_drops", "critic_sendbacks", "lead_actions"]
    return pd.concat([miss, alarm])[cols]


# ---------------------------------------------------------------- figures
def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_catch_rates(catch):
    fig, axes = plt.subplots(1, len(FLAWS), figsize=(15, 4.2), sharey=True)
    order = SYSTEMS[::-1]                      # first system on top
    y = np.arange(len(order))
    for ax, f in zip(axes, FLAWS):
        d = catch[catch.flaw == f].set_index("system").loc[order]
        vals = d["catch_rate"].to_numpy() * 100
        ax.barh(y, vals, height=0.72, color=[COLORS[s] for s in order], edgecolor="white",
                linewidth=2)
        for yi, v in zip(y, vals):
            ax.text(v + 2, yi, f"{v:.0f}%", va="center", fontsize=8, color=INK2)
        ax.set_xlim(0, 118)
        ax.set_xticks([0, 50, 100])
        ax.set_title(f, fontsize=11, color=INK, loc="left")
        _style(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABELS[s] for s in order], color=INK)
    fig.suptitle("Planted flaws caught, % of 45 runs (15 datasets x 3 seeds)", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_flaw_catch_rates.png", dpi=150)
    plt.close(fig)


def fig_score_drop(flaws):
    order = SYSTEMS[::-1]
    data = [flaws.loc[flaws.system == s, "score_drop"].dropna().to_numpy() for s in order]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bp = ax.boxplot(data, orientation="horizontal", widths=0.6, patch_artist=True, showfliers=True,
                    medianprops={"color": INK, "linewidth": 2},
                    flierprops={"marker": "o", "markersize": 3, "markerfacecolor": INK2,
                                "markeredgecolor": "none", "alpha": 0.5},
                    whiskerprops={"color": INK2}, capprops={"color": INK2})
    for patch, s in zip(bp["boxes"], order):
        patch.set_facecolor(COLORS[s])
        patch.set_edgecolor("white")
        patch.set_alpha(0.9)
    ax.axvline(0, color=INK2, linewidth=1, linestyle="--")
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels([LABELS[s] for s in order], color=INK)
    ax.set_xlabel("Score drop = validation ROC-AUC reported by the system - test ROC-AUC",
                  color=INK2, fontsize=9)
    ax.set_title("Gap between reported and unseen score on flawed data (225 runs per system)",
                 loc="left", fontsize=11, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_score_drop_boxplot.png", dpi=150)
    plt.close(fig)


def fig_accuracy_cost(sc, clean):
    # paired: each system's test AUC minus the plain pipeline's on the same dataset, so the
    # interval shows the difference between systems, not how much the datasets differ
    ref = clean[clean.system == "plain_pipeline"].groupby("dataset")["test_score"].mean()
    offsets = {"agents_no_critic": (10, -16), "agents_with_critic": (10, 6),
               "plain_pipeline": (10, 6), "agents_no_features": (10, -3)}
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axhline(0, color=INK2, linewidth=1, linestyle="--")
    for s in SYSTEMS:
        per_ds = clean[clean.system == s].groupby("dataset")["test_score"].mean()
        m, lo, hi = bootstrap_ci((per_ds - ref).dropna())
        t = clean.loc[clean.system == s, "time_s"].mean()
        ax.errorbar(t, m, yerr=[[m - lo], [hi - m]], fmt="o", markersize=9, color=COLORS[s],
                    ecolor=COLORS[s], elinewidth=2, capsize=0, markeredgecolor="white",
                    markeredgewidth=2, zorder=3)
        ax.annotate(LABELS[s], (t, m), textcoords="offset points",
                    xytext=offsets.get(s, (10, -3)), fontsize=8.5, color=INK)
    ax.annotate("(4 and 5 overlap: on clean data the critic\n rarely changes the model)",
                (clean.loc[clean.system == "agents_with_critic", "time_s"].mean(), 0),
                textcoords="offset points", xytext=(10, -40), fontsize=7.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("Mean wall-clock seconds per run (log scale)", color=INK2, fontsize=9)
    ax.set_ylabel("Test ROC-AUC minus plain pipeline, same dataset", color=INK2, fontsize=9)
    ax.set_title("Accuracy against cost on clean data (95% bootstrap CI over 15 datasets)",
                 loc="left", fontsize=11, color=INK)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_xlim(1, 2000)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_accuracy_vs_cost.png", dpi=150)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    clean, flaws = load()
    for name, df in [("clean", clean), ("flaws", flaws)]:
        counts = df.groupby("system").size()
        print(f"{name}: " + ", ".join(f"{s} {counts.get(s, 0)}" for s in SYSTEMS))
    sc = summary_clean(clean)
    sf, catch = summary_flaws(flaws)
    tests = run_tests(clean, flaws)
    fails = critic_failures(clean, flaws)
    sc.to_csv(TABLES / "summary_clean.csv", index=False)
    sf.to_csv(TABLES / "summary_flaws.csv", index=False)
    catch.to_csv(TABLES / "catch_rates.csv", index=False)
    tests.to_csv(TABLES / "stats_tests.csv", index=False)
    fails.to_csv(TABLES / "critic_failures.csv", index=False)
    fig_catch_rates(catch)
    fig_score_drop(flaws)
    fig_accuracy_cost(sc, clean)
    pd.set_option("display.width", 200)
    print(sc.drop(columns=["system"]).to_string(index=False))
    print(sf.drop(columns=["system"]).to_string(index=False))
    print(catch.pivot(index="label", columns="flaw", values="caught").loc[[LABELS[s] for s in SYSTEMS]])
    print(tests.drop(columns=["mean_ranks"]).to_string(index=False))
    print(f"critic failures: {len(fails)} rows -> results/tables/critic_failures.csv")


if __name__ == "__main__":
    main()
