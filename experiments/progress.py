"""Live progress of the experiments: runs done per system, crashes, time, last runs.

    python experiments/progress.py           # print once
    python experiments/progress.py --watch   # refresh every 20 s (Ctrl+C to stop)
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "raw" / "results.jsonl"
PLAN = ROOT / "results" / "raw" / "planned_runs.json"   # written by the runners: {experiment: n_jobs}


def load_rows() -> list:
    if not RESULTS.exists():
        return []
    rows = []
    with open(RESULTS, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def render() -> str:
    rows = load_rows()
    plan = json.loads(PLAN.read_text()) if PLAN.exists() else {}
    out = [f"Progress at {datetime.now():%H:%M:%S}   ({len(rows)} runs saved in total)", ""]

    exp_of = lambda r: "B flaws" if r.get("flaw", "none") != "none" else (
        "A final" if r.get("set") == "final" else "dev")
    groups = Counter((exp_of(r), r["system"]) for r in rows)
    crashes = Counter((exp_of(r), r["system"]) for r in rows if r.get("crashed"))
    secs = Counter()
    for r in rows:
        secs[(exp_of(r), r["system"])] += r.get("time_s") or 0

    out.append(f"{'experiment':10s} {'system':22s} {'done':>6s} {'planned':>8s} {'crashed':>8s} {'avg s':>7s}")
    for (exp, system) in sorted(groups):
        n = groups[(exp, system)]
        planned = plan.get(exp, {}).get(system, "")
        out.append(f"{exp:10s} {system:22s} {n:6d} {str(planned):>8s} {crashes[(exp, system)]:8d} "
                   f"{secs[(exp, system)] / n:7.0f}")
    for exp, systems in plan.items():
        for system, planned in systems.items():
            if (exp, system) not in groups:
                out.append(f"{exp:10s} {system:22s} {0:6d} {planned:>8} {0:8d} {'':>7s}")

    out += ["", "Last 8 runs:"]
    for r in rows[-8:]:
        status = "CRASH " + str(r.get("error", ""))[:60] if r.get("crashed") else (
            f"test AUC {r.get('test_score')}  drop {r.get('score_drop')}  caught {r.get('flaw_caught')}")
        out.append(f"  {r['run_id']:55s} {r.get('time_s') or 0:6.0f}s  {status}")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--every", type=int, default=20)
    args = ap.parse_args()
    if not args.watch:
        print(render())
        sys.exit()
    while True:
        os.system("cls" if os.name == "nt" else "clear")
        print(render())
        time.sleep(args.every)
