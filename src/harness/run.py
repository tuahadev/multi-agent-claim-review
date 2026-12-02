"""Review claims end to end and save one trace file per claim.

    python -m src.harness.run C0113 C0219            # traces -> runs/<timestamp>/<claim_id>.json
"""
import json
import os
import sys
import time
import warnings
from datetime import datetime

from src.harness.graph import build_graph
from src.paths import ROOT, system_version

warnings.filterwarnings("ignore")
RUNS = ROOT / "runs"


def _totals(state: dict) -> dict:
    runs = state.get("agent_runs", [])
    return {
        "agent_runs": len(runs),
        "llm_calls": sum(r["llm_calls"] for r in runs),
        "tokens": sum(r["tokens"] for r in runs),
        "cached_calls": sum(r["cached_calls"] for r in runs),
        "tool_calls": sum(len(r["tool_calls"]) for r in runs),
        "failed_tool_calls": sum(not t["ok"] for r in runs for t in r["tool_calls"]),
        "invalid_agent_outputs": sum(not r["valid"] for r in runs),
    }


def review_claim(claim_id: str, graph=None, out_dir=None, on_events=None) -> dict:
    """Run the whole team on one claim. `on_events(list_of_new_events)` (optional) is called after
    each graph step, so a UI can show agents finishing one by one."""
    graph = graph or build_graph()
    cap = int(os.getenv("CHALLENGE_ROUNDS", "1"))
    started = time.time()
    inputs = {"claim_id": claim_id, "challenge_cap": cap, "reports": {},
              "challenge_round": 0, "compatible_pairs": [], "rework_counts": {}}
    config = {"recursion_limit": 50}
    if on_events is None:
        state = graph.invoke(inputs, config)
    else:
        state, seen = {}, 0
        for state in graph.stream(inputs, config, stream_mode="values"):
            events = state.get("events", [])
            if len(events) > seen:
                on_events(events[seen:])
                seen = len(events)
    result = {
        "claim_id": claim_id,
        "outcome": state.get("outcome"),
        "final_decision": state.get("final_decision"),
        "supervisor_recommendation": (state.get("supervisor") or {}).get("decision"),
        "escalation_reasons": state.get("escalation_reasons", []),
        "challenge_rounds": state.get("challenge_round", 0),
        "reworks": state.get("rework_log", []),
        "seconds": round(time.time() - started, 1),
        "config": {"challenge_cap": cap, "model": os.getenv("LLM_MODEL"), "system_version": system_version(),
                   "parallel": os.getenv("PARALLEL_SPECIALISTS", "0")},
        "totals": _totals(state),
        "explanation": (state.get("supervisor") or {}).get("explanation"),
        "state": {k: state.get(k) for k in ("intake", "reports", "supervisor", "challenge_log", "compatible_pairs")},
        "events": state.get("events", []),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{claim_id}.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return result


def summary_line(r: dict) -> str:
    t = r["totals"]
    if r["outcome"] == "escalated":
        decision = f"ESCALATED (supervisor said {r['supervisor_recommendation']})"
    elif r["outcome"] == "sent_back":
        decision = "SENT BACK"
    else:
        decision = r["final_decision"].upper()
    return (f"{r['claim_id']}: {decision} | challenge rounds {r['challenge_rounds']} | reworks {len(r['reworks'])} | "
            f"{t['llm_calls']} LLM calls, {t['tokens']} tokens, {r['seconds']}s")


def main(claim_ids: list[str]) -> None:
    out_dir = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S")
    graph = build_graph()
    for cid in claim_ids:
        r = review_claim(cid, graph, out_dir)
        print(summary_line(r))
        for e in r["events"]:
            if e["type"] == "route":
                print(f"   route {e['from']:>15} -> {e['to']:<11} {'; '.join(e['reasons'])}")
            elif e["type"] == "challenge_round":
                for p in e["pairs"]:
                    print(f"   challenge {p['round']}: {p['pair']} {p['verdicts_before']} -> {p['verdicts_after']} "
                          f"{p['responses']} => {p['outcome']}")
        if r["escalation_reasons"]:
            print("   escalation:", r["escalation_reasons"])
    print(f"traces saved to {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
