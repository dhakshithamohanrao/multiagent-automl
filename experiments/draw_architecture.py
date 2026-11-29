"""Draws docs/architecture.png: the agent graph of system 5, as built in src/graph/workflow.py.

    python experiments/draw_architecture.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, INK2, LINE = "#0b0b0b", "#52514e", "#8a8984"
AGENT, CRITIC, CODE, DATA = "#cde2fb", "#c9ecd9", "#ecebe7", "#fde7c2"

BOXES = {   # name: (x, y, w, h, fill, title, subtitle)
    "data": (0.2, 6.2, 2.3, 1.1, DATA, "Data", "train / validation split\n(test split locked)"),
    "profiler": (3.2, 6.2, 2.3, 1.1, AGENT, "Profiler", "types, missing values,\nbalance, duplicates"),
    "fe": (6.2, 6.2, 2.3, 1.1, AGENT, "Feature engineer", "column selection,\nextra features"),
    "trainer": (9.2, 6.2, 2.3, 1.1, AGENT, "Trainer", "4 models, Optuna tuning,\ntraining cache"),
    "evaluator": (9.2, 4.0, 2.3, 1.1, AGENT, "Evaluator", "validation ROC-AUC, F1,\nrare-class recall"),
    "critic": (6.2, 4.0, 2.3, 1.1, CRITIC, "Critic", "leak, ID, duplicates, time,\nimbalance, overfit checks"),
    "fix": (6.2, 1.8, 2.3, 1.1, CRITIC, "Critic fix", "drop flagged columns\n(max 3 send-backs)"),
    "lead": (3.2, 4.0, 2.3, 1.1, AGENT, "Lead (LLM)", "add_features, tune_more,\nfix_imbalance, finish"),
    "apply": (3.2, 1.8, 2.3, 1.1, AGENT, "Apply action", "max 4 decisions"),
    "test": (0.2, 4.0, 2.3, 1.1, CODE, "score_on_test()", "the only code that\nreads the test split"),
    "explain": (0.2, 1.8, 2.3, 1.1, AGENT, "Explainer + Reporter", "feature influence,\nmarkdown report"),
}


def center(name, side):
    x, y, w, h = BOXES[name][:4]
    return {"l": (x, y + h / 2), "r": (x + w, y + h / 2), "t": (x + w / 2, y + h),
            "b": (x + w / 2, y)}[side]


def arrow(ax, a, sa, b, sb, label=None, rad=0.0, lx=0, ly=0, color=LINE):
    p0, p1 = center(a, sa), center(b, sb)
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14, color=color,
                                 linewidth=1.6, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2))
    if label:
        ax.text((p0[0] + p1[0]) / 2 + lx, (p0[1] + p1[1]) / 2 + ly, label, fontsize=8.5,
                color=INK2, ha="center", va="center",
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none"})


def path(ax, pts):
    """A right-angled connector through the given points, with an arrow head at the end."""
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, color=LINE, linewidth=1.6, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=14,
                                 color=LINE, linewidth=1.6, shrinkA=0, shrinkB=2))


def main():
    fig, ax = plt.subplots(figsize=(12, 7.6))
    ax.set_xlim(0, 11.7)
    ax.set_ylim(0.7, 8.1)
    ax.axis("off")
    for name, (x, y, w, h, fill, title, sub) in BOXES.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fill, ec="white", linewidth=2))
        ax.text(x + w / 2, y + h - 0.3, title, ha="center", va="center", fontsize=11,
                color=INK, weight="bold")
        ax.text(x + w / 2, y + 0.38, sub, ha="center", va="center", fontsize=8.2, color=INK2)

    arrow(ax, "data", "r", "profiler", "l")
    arrow(ax, "profiler", "r", "fe", "l")
    arrow(ax, "fe", "r", "trainer", "l")
    arrow(ax, "trainer", "b", "evaluator", "t")
    arrow(ax, "evaluator", "l", "critic", "r")
    arrow(ax, "critic", "l", "lead", "r")
    ax.text(5.85, 4.8, "approve", fontsize=8.5, color=INK2, ha="center")
    arrow(ax, "lead", "l", "test", "r")
    ax.text(2.85, 4.8, "finish", fontsize=8.5, color=INK2, ha="center")
    arrow(ax, "critic", "b", "fix", "t")
    ax.text(7.45, 3.45, "serious flag\nthat can be fixed", fontsize=8.5, color=INK2, ha="left")
    arrow(ax, "lead", "b", "apply", "t")
    ax.text(4.45, 3.45, "an action", fontsize=8.5, color=INK2, ha="left")
    arrow(ax, "test", "b", "explain", "t")
    # loops back to the feature engineer, routed through the gaps between the columns
    path(ax, [(5.5, 2.35), (5.85, 2.35), (5.85, 5.75), (6.7, 5.75), (6.7, 6.2)])
    ax.text(5.97, 3.0, "rerun", fontsize=8.5, color=INK2, rotation=90, va="bottom")
    path(ax, [(8.5, 2.35), (8.85, 2.35), (8.85, 5.75), (8.0, 5.75), (8.0, 6.2)])
    ax.text(8.97, 3.0, "retrain", fontsize=8.5, color=INK2, rotation=90,
            va="bottom")

    ax.text(0.2, 7.85, "System 5: multi-agent AutoML with a critic (LangGraph)", fontsize=13,
            color=INK, weight="bold")
    ax.text(0.2, 7.52, "System 4 is the same graph without the critic (evaluator -> lead). "
            "Experiment C removes the add_features action.", fontsize=9, color=INK2)
    for i, (fill, label) in enumerate([(AGENT, "agent"), (CRITIC, "critic"),
                                       (CODE, "fixed code"), (DATA, "data")]):
        ax.add_patch(FancyBboxPatch((7.0 + i * 1.18, 1.0), 0.28, 0.22,
                                    boxstyle="round,pad=0.01", fc=fill, ec="none"))
        ax.text(7.35 + i * 1.18, 1.11, label, fontsize=8.5, color=INK2, va="center")
    ax.text(0.2, 1.11, "LLM: Gemini 3.5 Flash-Lite, temperature 0. Every LLM decision is\n"
            "checked by code and falls back to a fixed rule if it is invalid.", fontsize=8.5,
            color=INK2, va="center")
    out = ROOT / "docs" / "architecture.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
