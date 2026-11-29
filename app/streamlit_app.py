"""Demo: a multi-agent AutoML team with a critic.

    streamlit run app/streamlit_app.py

Two modes:
- Examples (default): real runs from the final experiments, precomputed. No API key, no cost.
- Your CSV: runs system 5 (agents + critic) on an uploaded binary-classification CSV.
  Needs LLM_API_KEY in .env (a Gemini key) and takes a few minutes.

On a host with only app/requirements.txt installed (Streamlit Community Cloud), the agent
libraries are missing and the app shows the examples only, so a public copy never spends
anyone's API credit. Setting DEMO_ONLY=1 forces the same.
"""
import importlib.util
import io
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEMO_DIR = ROOT / "app" / "demo"

DEMO_ONLY = (os.getenv("DEMO_ONLY") == "1"
             or importlib.util.find_spec("langgraph") is None)

st.set_page_config(page_title="Multi-agent AutoML with a critic", layout="wide")


# ------------------------------------------------------------------ helpers
def sections(report: str) -> dict:
    """Split the markdown report into its '## ' sections."""
    parts = re.split(r"^## ", report, flags=re.M)
    return {p.split("\n", 1)[0].strip(): p.split("\n", 1)[1].strip() if "\n" in p else ""
            for p in parts[1:]}


def fmt(x, digits=3):
    return "-" if x is None else f"{x:.{digits}f}"


def render(payload: dict):
    row, report = payload["row"], payload.get("report", "")
    sec = sections(report)

    if row.get("crashed"):
        st.error(f"The run failed: {row.get('error', 'unknown error')}")
        return

    st.subheader("Scores")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reported score (validation ROC-AUC)", fmt(row.get("val_score")))
    c2.metric("Score on unseen test data", fmt(row.get("test_score")))
    c3.metric("Gap (reported - test)", fmt(row.get("score_drop")),
              help="A large positive gap means the reported score was too optimistic.")
    c4.metric("Run time", f"{row.get('time_s', 0):.0f} s")
    nc = payload.get("no_critic_row")
    if nc:
        st.caption(f"Same data, same agents **without the critic** (system 4): reported "
                   f"{fmt(nc.get('val_score'))}, test {fmt(nc.get('test_score'))}, "
                   f"gap {fmt(nc.get('score_drop'))}.")

    if row.get("flaw_caught") is not None:          # known only for runs with a planted flaw
        if row["flaw_caught"]:
            st.success("Ground truth: the planted flaw was caught or made harmless.")
        else:
            st.error("Ground truth: the planted flaw was NOT caught. This run is a silent "
                     "mistake: the reported score is far above the score on unseen data.")

    st.subheader("Data problems found by the critic")
    flags = row.get("flags_raised") or []
    drops = [c for cols in (row.get("critic_drops") or []) for c in cols]
    if drops:
        st.warning("Dropped by the critic: " + ", ".join(f"`{c}`" for c in drops))
    if flags:
        st.warning("Still flagged at the end (could not be fixed by dropping columns): "
                   + ", ".join(f"`{f}`" for f in flags))
    if not flags and not drops:
        st.success("No problems flagged.")
    if row.get("critic_sendbacks"):
        st.caption(f"The critic sent the work back {row['critic_sendbacks']} time(s).")
    if "Critic" in sec:
        st.markdown(sec["Critic"])

    left, right = st.columns(2)
    with left:
        st.subheader("Data profile")
        st.markdown(sec.get("Data profile", "-"))
        st.subheader("Decisions of the lead agent")
        st.markdown(sec.get("Decisions", "-"))
    with right:
        st.subheader("Models compared (validation)")
        st.markdown(sec.get("Models compared (validation)", "-"))
        st.subheader("Explanation")
        st.markdown(sec.get("Explanation", "-"))

    with st.expander("Full report"):
        st.markdown(report)
    st.download_button("Download the report (.md)", report,
                       file_name=f"report_{payload.get('dataset', 'upload')}.md")


def read_csv(upload):
    """Read an uploaded file, turning every way it can fail into one plain message."""
    raw = upload.getvalue()
    if not raw.strip():
        return None, "The file is empty."
    for enc in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=enc, sep=None, engine="python")
            break
        except UnicodeDecodeError:
            continue
        except Exception as e:                      # parser errors, binary files, ...
            return None, f"This does not look like a CSV file ({type(e).__name__})."
    else:
        return None, "Could not read the text encoding of the file."
    if df.shape[1] < 2:
        return None, "Only one column was found. Is the file comma- or semicolon-separated?"
    return df, None


# ------------------------------------------------------------------ page
st.title("Multi-agent AutoML with a critic")
st.markdown(
    "A team of LLM agents (profiler, feature engineer, trainer, evaluator, lead) builds a "
    "classifier; a **critic agent** checks the work for leaks, ID columns, duplicate rows, "
    "class imbalance and time-order problems before a result is accepted. In the final "
    "experiments it caught **96% of planted flaws**, against 17-27% for AutoGluon, FLAML and a "
    "single LLM. Details: [docs/report.md](https://github.com/dhakshithamohanrao/multiagent-automl/blob/main/docs/report.md).")

if DEMO_ONLY:
    mode = "Examples"
    st.sidebar.caption("Hosted demo: saved runs only. To run the agents on your own CSV, clone "
                       "the [repository](https://github.com/dhakshithamohanrao/multiagent-automl) "
                       "and add a Gemini key.")
else:
    mode = st.sidebar.radio("Mode", ["Examples (no API key)", "Run on my CSV"])

if mode.startswith("Examples"):
    files = sorted(DEMO_DIR.glob("*.json"))
    if not files:
        st.error("No examples found in app/demo. Run: python experiments/make_demo_examples.py")
        st.stop()
    examples = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    choice = st.sidebar.radio("Example", range(len(examples)),
                              format_func=lambda i: examples[i]["title"])
    ex = examples[choice]
    st.header(ex["title"])
    st.info(f"**Dataset:** {ex['dataset']} (seed {ex['seed']}). {ex['note']}  \n"
            "This is a saved run from the final experiments; nothing is computed now.")
    render(ex)

else:
    st.header("Run the agent team on your CSV")
    st.markdown("Binary classification only: one target column with two classes, "
                "100 to 50,000 rows. A run takes about 2-6 minutes.")
    has_key = bool(os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY"))
    if not has_key:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        has_key = bool(os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY"))
    if not has_key:
        st.warning("No API key found. Add `LLM_API_KEY=<your Gemini key>` to a `.env` file in "
                   "the project folder and restart, or use the examples (no key needed).")

    upload = st.file_uploader("CSV file", type=["csv", "txt"])
    if upload is not None:
        df, err = read_csv(upload)
        if err:
            st.error(err)
            st.stop()
        st.caption(f"{len(df):,} rows x {df.shape[1]} columns")
        st.dataframe(df.head(10), use_container_width=True)
        target = st.selectbox("Target column (what to predict)", list(df.columns),
                              index=len(df.columns) - 1)
        from src.graph.upload import check_csv
        problems = check_csv(df, target)
        for p in problems:
            st.error(p)
        if st.button("Run", type="primary", disabled=bool(problems) or not has_key):
            from src.graph.upload import run_upload
            with st.spinner("The agents are profiling, training and checking (2-6 minutes)..."):
                try:
                    result = run_upload(df, target)
                except Exception as e:
                    st.error(f"The run failed: {type(e).__name__}: {e}")
                    st.stop()
            result["dataset"] = upload.name
            render(result)
