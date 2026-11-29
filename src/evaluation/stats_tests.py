"""Statistics for Phase 9: bootstrap confidence intervals, Friedman and Wilcoxon tests.

All tests work on *blocks* (a dataset, or a dataset x flaw pair) so that every system is compared
on the same problems. Seeds are averaged inside a block first: three seeds of one dataset are not
three independent samples.
"""
import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_ci(values, n_boot: int = 10_000, level: float = 0.95, seed: int = 0):
    """Mean and percentile bootstrap confidence interval. Returns (mean, low, high)."""
    x = np.asarray(pd.Series(values).dropna(), dtype=float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def block_table(df: pd.DataFrame, value: str, blocks: list, systems: list) -> pd.DataFrame:
    """One row per block, one column per system: the seed-average of `value`.

    Blocks where any system has no value at all (every seed crashed) are dropped, because the
    paired tests need every system on every block.
    """
    t = (df[df["system"].isin(systems)]
         .groupby(blocks + ["system"])[value].mean()
         .unstack("system")[systems])
    return t.dropna()


def friedman(df: pd.DataFrame, value: str, blocks: list, systems: list) -> dict:
    t = block_table(df, value, blocks, systems)
    stat, p = stats.friedmanchisquare(*[t[s].to_numpy() for s in systems])
    return {"test": "friedman", "metric": value, "systems": " vs ".join(systems),
            "n_blocks": len(t), "statistic": float(stat), "p_value": float(p),
            "mean_ranks": t.rank(axis=1, ascending=False).mean().round(2).to_dict()}


def wilcoxon_pair(df: pd.DataFrame, value: str, blocks: list, a: str, b: str) -> dict:
    """Paired signed-rank test of system a against system b. Ties (zero differences) are
    dropped by scipy's default; the count of non-tied blocks is reported."""
    t = block_table(df, value, blocks, [a, b])
    d = t[a] - t[b]
    nonzero = int((d != 0).sum())
    if nonzero == 0:
        stat, p = np.nan, 1.0
    else:
        stat, p = stats.wilcoxon(t[a], t[b])
    return {"test": "wilcoxon", "metric": value, "systems": f"{a} vs {b}",
            "n_blocks": len(t), "n_untied": nonzero, "statistic": float(stat),
            "p_value": float(p), "mean_diff": float(d.mean()), "median_diff": float(d.median())}
