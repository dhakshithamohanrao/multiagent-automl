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
import hashlib
import importlib.util
import io
import json
import os
import re
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEMO_DIR = ROOT / "app" / "demo"
SAMPLE_CSV = DEMO_DIR / "sample_diabetes_with_leak.csv"
REPO = "https://github.com/dhakshithamohanrao/multiagent-automl"

DEMO_ONLY = (os.getenv("DEMO_ONLY") == "1"
             or importlib.util.find_spec("langgraph") is None)

st.set_page_config(page_title="Multi-agent AutoML with a critic",
                   page_icon=":material/verified_user:", layout="wide")

MODEL_NAMES = {"logistic_regression": "Logistic regression", "random_forest": "Random forest",
               "xgboost": "XGBoost", "lightgbm": "LightGBM"}

# The critic's checks, as named in src/agents/critic.py.
CHECKS = [
    ("single_feature_leakage", "Leak", "A column predicts the answer almost perfectly on its own."),
    ("suspicious_names", "Suspicious name", "A column name hints at the answer."),
    ("id_like_columns", "ID column", "A column is a unique row number or code."),
    ("duplicate_overlap", "Duplicates", "Rows in the checking data also appear in the training data."),
    ("time_split_check", "Time order", "Dated data was split so the model sees the future."),
    ("imbalance_check", "Imbalance", "The rare class is mostly missed by the chosen model."),
    ("overfit_gap_check", "Overfitting", "The training score is far above the checking score."),
]
PIPELINE = [("search", "Profiler"), ("tune", "Feature engineer"), ("model_training", "Trainer"),
            ("rule", "Evaluator"), ("verified_user", "Critic"), ("account_tree", "Lead"),
            ("lock", "Locked test"), ("description", "Report")]


# ------------------------------------------------------------------ parsing the report
def sections(report: str) -> dict:
    """Split the markdown report into its '## ' sections."""
    parts = re.split(r"^## ", report, flags=re.M)
    return {p.split("\n", 1)[0].strip(): p.split("\n", 1)[1].strip() if "\n" in p else ""
            for p in parts[1:]}


def models_table(sec: dict):
    """The 'Models compared' markdown table as a DataFrame."""
    lines = [ln for ln in sec.get("Models compared (validation)", "").splitlines()
             if ln.startswith("|") and not ln.startswith("|---")]
    if len(lines) < 2:
        return None
    cells = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines]
    df = pd.DataFrame(cells[1:], columns=cells[0])
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def top_features(sec: dict):
    m = re.search(r"Top features:\s*(.+)", sec.get("Explanation", ""))
    if not m:
        return None
    rows = re.findall(r"([^,]+?)\s*\((\d+(?:\.\d+)?)%\)", m.group(1))
    return pd.DataFrame([(n.strip(), float(p)) for n, p in rows], columns=["Feature", "Share (%)"])


def critic_fixes(sec: dict) -> dict:
    """check name -> columns the critic dropped for it."""
    out = {}
    for col, check in re.findall(r"`([^`]+)`: dropped by critic: (\w+)",
                                 sec.get("Columns dropped", "")):
        out.setdefault(check, []).append(col)
    return out


def check_status(row: dict, sec: dict) -> list:
    fixed, flagged = critic_fixes(sec), set(row.get("flags_raised") or [])
    out = []
    for key, label, meaning in CHECKS:
        if key in fixed:
            out.append((label, meaning, "fixed", "Dropped " + ", ".join(f"`{c}`" for c in fixed[key])))
        elif key in flagged:
            out.append((label, meaning, "flagged", "Still flagged at the end"))
        else:
            out.append((label, meaning, "passed", "No problem found"))
    return out


def fmt(x, digits=3):
    return "-" if x is None else f"{x:.{digits}f}"


# ------------------------------------------------------------------ result view
def verdict(row: dict, statuses: list):
    """(colour, icon, headline) for the trust verdict."""
    if row.get("flaw_caught") in (0, False):
        return "red", ":material/gpp_bad:", "Silent mistake: a planted flaw was missed"
    if any(s[2] == "flagged" for s in statuses):
        return "orange", ":material/warning:", "Use with care: a problem could not be fixed"
    if any(s[2] == "fixed" for s in statuses):
        return "green", ":material/verified_user:", "Trustworthy after the critic's fix"
    return "green", ":material/verified_user:", "Passed all critic checks"


def render(payload: dict):
    row, report = payload["row"], payload.get("report", "")
    sec = sections(report)
    if row.get("crashed"):
        st.error(row.get("error", "unknown error"), title="The run failed")
        return
    statuses = check_status(row, sec)
    color, icon, headline = verdict(row, statuses)
    best = row.get("best_model")
    nc = payload.get("no_critic_row")

    def vs(key, digits=3, unit=""):
        if not nc or row.get(key) is None or nc.get(key) is None:
            return None
        diff = row[key] - nc[key]
        if round(diff, digits) == 0:
            return None                                # identical runs: no delta noise
        return f"{diff:+.{digits}f}{unit} vs. no critic"

    # --- verdict card
    with st.container(border=True):
        top = st.container(horizontal=True, vertical_alignment="center")
        top.markdown(f"**Recommended model:** :{color}-badge[{MODEL_NAMES.get(best, best)}]")
        top.badge(headline, icon=icon, color=color)
        if payload.get("positive_class") is not None:
            top.caption(f"Predicting: `{payload.get('target', 'target')} = {payload['positive_class']}`")
        cards = st.container(horizontal=True)
        cards.metric("Reported score", fmt(row.get("val_score")), vs("val_score"),
                     delta_color="off", border=True, height="stretch",
                     help="Validation ROC-AUC: what the system tells you (1.0 = perfect, 0.5 = guessing).")
        cards.metric("Score on unseen data", fmt(row.get("test_score")), vs("test_score"),
                     border=True, height="stretch", help="ROC-AUC on the locked test split, read once at the end.")
        cards.metric("Gap", fmt(row.get("score_drop")), vs("score_drop"),
                     delta_color="inverse", border=True, height="stretch",
                     help="Reported minus unseen. Near 0 means the reported score was honest.")
        cards.metric("Run time", f"{row.get('time_s', 0):.0f} s", vs("time_s", 0, " s"),
                     delta_color="off", border=True, height="stretch")
        if nc:
            st.caption(f"Same data, same agents **without the critic**: reported "
                       f"{fmt(nc.get('val_score'))}, unseen {fmt(nc.get('test_score'))}, "
                       f"gap {fmt(nc.get('score_drop'))}.")

    tabs = st.tabs([":material/fact_check: Critic checks", ":material/leaderboard: Models",
                    ":material/account_tree: Data and decisions", ":material/lightbulb: Explanation",
                    ":material/article: Full report"])

    with tabs[0]:
        badge = {"passed": ":green-badge[:material/check: Passed]",
                 "fixed": ":blue-badge[:material/build: Fixed]",
                 "flagged": ":orange-badge[:material/flag: Flagged]"}
        grid = st.columns(2)
        for i, (label, meaning, state, detail) in enumerate(statuses):
            with grid[i % 2].container(border=True):
                st.markdown(f"**{label}** &nbsp; {badge[state]}")
                st.caption(f"{meaning} {detail}.")
        sends = row.get("critic_sendbacks") or 0
        st.caption(f"The critic sent the work back {sends} time(s). "
                   + sec.get("Critic", "").split("\n")[0])
        if row.get("flaw_caught") in (0, False):
            st.error("The planted leak scored just under the critic's leak threshold (0.97), so "
                     "every check passed while the reported score was far too high. This is one "
                     "of the critic's 10 misses in 225 planted flaws.",
                     icon=":material/gpp_bad:", title="Ground truth: not caught")

    with tabs[1]:
        mt = models_table(sec)
        if mt is not None:
            mt.insert(0, "Pick", mt["Model"].eq(best).map({True: "Recommended", False: ""}))
            mt["Model"] = mt["Model"].map(lambda m: MODEL_NAMES.get(m, m))
            mt = mt.sort_values("ROC-AUC", ascending=False)
            prog = {c: st.column_config.ProgressColumn(c, min_value=0.5, max_value=1.0, format="%.4f")
                    for c in mt.columns[2:]}
            st.dataframe(mt, hide_index=True, column_config=prog,
                         alt="Validation scores of the four models compared")
            st.caption("Four models are tuned and compared on the validation split; the best "
                       "ROC-AUC is recommended. Bars run from 0.5 (guessing) to 1.0 (perfect).")
        m = re.search(r"Final score on the locked test set \(ROC-AUC\): ([\d.]+)", report)
        if m:
            st.markdown(f":material/lock: Final score on the locked test set: **{m.group(1)}**")

    with tabs[2]:
        left, right = st.columns(2)
        with left.container(border=True):
            st.markdown("**:material/table_chart: Data profile**")
            st.markdown(sec.get("Data profile", "-"))
            if sec.get("Columns dropped", "- none").strip() != "- none":
                st.markdown("**Columns dropped**")
                st.markdown(sec["Columns dropped"])
        with right.container(border=True):
            st.markdown("**:material/account_tree: Decisions of the lead agent**")
            for line in sec.get("Decisions", "").splitlines():
                m = re.match(r"\d+\.\s*(\w+)\s*(.*?)\s*\[(\w+)\]:\s*(.*)", line)
                if not m:
                    continue
                action, arg, source, why = m.groups()
                tag = {"critic": "orange", "llm": "violet"}.get(source, "gray")
                st.markdown(f"`{action}` {arg} :{tag}-badge[{source}]")
                st.caption(why)

    with tabs[3]:
        feats = top_features(sec)
        if feats is not None and len(feats):
            bars = (alt.Chart(feats).mark_bar(cornerRadiusEnd=4, size=18)
                    .encode(x=alt.X("Share (%):Q", title="Share of the model's influence (%)",
                                   axis=alt.Axis(tickCount=5)),
                            y=alt.Y("Feature:N", sort="-x", title=None),
                            tooltip=["Feature", "Share (%)"]))
            labels = bars.mark_text(align="left", dx=4).encode(text=alt.Text("Share (%):Q", format=".0f"))
            st.altair_chart(bars + labels, height=40 * len(feats) + 40,
                            alt="Top features by share of the model's influence")
        st.markdown(re.sub(r"\n*Top features:.*", "", sec.get("Explanation", "-")))

    with tabs[4]:
        st.download_button("Download the report (.md)", report, icon=":material/download:",
                           file_name=f"report_{payload.get('dataset', 'upload')}.md")
        with st.container(border=True):
            st.markdown(report)


def read_csv(raw: bytes):
    """Read an uploaded file, turning every way it can fail into one plain message."""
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
with st.sidebar:
    st.subheader("AutoML with a critic", icon=":material/verified_user:")
    if DEMO_ONLY:
        mode = "Examples"
        st.caption(f"Hosted demo: saved runs only. To run the agents on your own CSV, clone the "
                   f"[repository]({REPO}) and add a Gemini key.")
    else:
        mode = st.radio("Mode", ["Examples", "Run on my CSV"],
                        captions=["Saved runs, no API key", "Your data, 2-6 minutes"])
    st.markdown("**What the critic checks**")
    st.markdown(" ".join(f":gray-badge[{label}]" for _, label, _ in CHECKS))
    st.caption(f"[Report]({REPO}/blob/main/docs/report.md) · [Code]({REPO})")

st.title("Multi-agent AutoML with a critic", icon=":material/verified_user:")
st.markdown("A team of LLM agents builds a classifier from your table. A **critic agent** checks "
            "the work for leaks, ID columns, duplicates, time-order and imbalance problems before "
            "the result is accepted, so a great-looking score is also an honest one.")
st.markdown(" :material/arrow_right_alt: ".join(
    f":orange-badge[:material/{i}: {n}]" if n == "Critic" else f":blue-badge[:material/{i}: {n}]"
    for i, n in PIPELINE))

if mode == "Examples":
    with st.container(horizontal=True):
        st.metric("Planted flaws caught", "96%", "vs. 17-27% for the others", delta_color="off",
                  delta_arrow="off", border=True)
        st.metric("Silent mistakes", "10 of 225", "vs. 127-187 for the others", delta_color="off",
                  delta_arrow="off", border=True)
        st.metric("Accuracy on clean data", "0.932", "tied with all systems", delta_color="off",
                  delta_arrow="off", border=True)
        st.metric("Final experiment runs", "1,890", "15 datasets, 7 systems", delta_color="off",
                  delta_arrow="off", border=True)

    files = sorted(DEMO_DIR.glob("*.json"))
    if not files:
        st.error("Run: python experiments/make_demo_examples.py", title="No examples found")
        st.stop()
    examples = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    short = ["Leak caught", "Leak missed", "Time order", "Real duplicates"]
    choice = st.segmented_control(
        "Saved run", range(len(examples)), default=0, required=True,
        format_func=lambda i: short[i] if i < len(short) else examples[i]["title"])
    ex = examples[choice]
    st.header(ex["title"])
    st.caption(f":material/dataset: **{ex['dataset']}** (seed {ex['seed']}). {ex['note']} "
               "This is a saved run from the final experiments; nothing is computed now.")
    render(ex)

else:
    st.header("Run the agent team on your CSV", icon=":material/upload_file:")
    has_key = bool(os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY"))
    if not has_key:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        has_key = bool(os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY"))
    if not has_key:
        st.warning("Add `LLM_API_KEY=<your Gemini key>` to a `.env` file in the project folder "
                   "and restart, or use the examples.", title="No API key found")

    with st.container(border=True):
        st.markdown("**1. Choose data** · binary classification, 100 to 50,000 rows")
        use_sample = st.toggle("Use the sample file (diabetes, 150 rows, with a hidden leak "
                               "column `followup_score`)")
        upload = None if use_sample else st.file_uploader("CSV file", type=["csv", "txt"])

    if use_sample:
        raw, name = SAMPLE_CSV.read_bytes(), SAMPLE_CSV.name
    elif upload is not None:
        raw, name = upload.getvalue(), upload.name
    else:
        raw, name = None, None

    if raw is not None:
        df, err = read_csv(raw)
        if err:
            st.error(err, title="Could not read the file")
            st.stop()
        with st.container(border=True):
            st.markdown(f"**2. Check the data** · {len(df):,} rows x {df.shape[1]} columns")
            st.dataframe(df.head(50), height=220, alt="First rows of the uploaded data")
            target = st.selectbox("Target column (what to predict)", list(df.columns),
                                  index=len(df.columns) - 1)
            from src.graph.upload import check_csv
            problems = check_csv(df, target)
            for p in problems:
                st.error(p, icon=":material/error:")
            if not problems:
                from src.graph.upload import positive_class
                counts = df[target].value_counts()
                st.success(f"Ready to run. Classes: {counts.index[0]} ({counts.iloc[0]} rows), "
                           f"{counts.index[1]} ({counts.iloc[1]} rows). The model will predict "
                           f"`{target} = {positive_class(df[target])}` (the rarer class, or the "
                           "last one when tied).", icon=":material/check_circle:")

        run_id = hashlib.sha1(raw + str(target).encode()).hexdigest()
        with st.container(border=True):
            st.markdown("**3. Run the agents** · 2-6 minutes, a fraction of a cent of API credit")
            clicked = st.button("Run the agent team", type="primary", icon=":material/play_arrow:",
                                disabled=bool(problems) or not has_key)
        if clicked:
            from src.graph.upload import run_upload
            with st.status("The agents are working (2-6 minutes)...", expanded=True) as status:
                st.write(" → ".join(n for _, n in PIPELINE))
                st.caption("The critic may send the work back up to 3 times before approving.")
                try:
                    result = run_upload(df, target)
                except Exception as e:
                    status.update(label="The run failed", state="error")
                    st.error(f"{type(e).__name__}: {e}")
                    st.stop()
                status.update(label="Done", state="complete", expanded=False)
            result["dataset"] = Path(name).stem
            result["target"] = target
            st.session_state["result"] = {"id": run_id, "payload": result}
        saved = st.session_state.get("result")
        if saved and saved["id"] == run_id:            # keep the result across reruns (tabs, download)
            st.header("Result", icon=":material/insights:")
            render(saved["payload"])
