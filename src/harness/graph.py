"""LangGraph orchestration (spec §5).

    intake ──complete──► policy ─► damage ─► fraud ─► check_conflicts
       │                (or all three in parallel)          │
       └─send_back──► sent_back           challenge ◄─open conflict & round < cap
                                              │  └──► check_conflicts (loop)
                                              ▼
                       supervisor ◄── rework ◄─┐
                           │                   │
                           ├── rework ─────────┘ (once per agent)
                           ├── escalate  (any hard signal)
                           └── finalize

Routing decisions come from src/harness/routing.py (pure, unit-tested). Nodes record every
decision in `events`, so each claim run leaves a complete trace.
"""
import json
import operator
import os
import time
from collections import defaultdict
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents import agents as agent_impl
from src.agents import prompts
from src.agents.llm import AgentResult
from src.harness import routing
from src.paths import MODELS

# Indirection so tests can swap in fake agents without any API calls.
AGENTS = {
    "intake": lambda cid, intake=None, context=None, challenge=False: agent_impl.run_intake(cid, context),
    "policy": agent_impl.run_policy,
    "damage": agent_impl.run_damage,
    "fraud": agent_impl.run_fraud,
    "supervisor": agent_impl.run_supervisor,
}


def fraud_band() -> tuple[float, float]:
    band = json.loads((MODELS / "fraud_config.json").read_text())["uncertain_band"]
    return band["low"], band["high"]


def _merge(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


class ClaimState(TypedDict, total=False):
    claim_id: str
    challenge_cap: int
    intake: dict | None
    reports: Annotated[dict, _merge]          # latest policy/damage/fraud reports (None = failed)
    challenge_round: int
    compatible_pairs: list
    challenge_log: Annotated[list, operator.add]
    rework_counts: dict
    rework_log: Annotated[list, operator.add]
    supervisor: dict | None
    next: str                                  # route chosen by the last decision node
    outcome: str                               # final | escalated | sent_back
    final_decision: str | None
    escalation_reasons: list
    events: Annotated[list, operator.add]
    agent_runs: Annotated[list, operator.add]


def _now() -> float:
    return round(time.time(), 3)


def _run(agent: str, phase: str, state: ClaimState, **kwargs) -> tuple[AgentResult, dict]:
    if agent == "supervisor":
        res = AGENTS[agent](state["claim_id"], **kwargs)
    else:
        res = AGENTS[agent](state["claim_id"], intake=state.get("intake"), **kwargs)
    record = {
        "t": _now(), "type": "agent_run", "agent": agent, "phase": phase, "valid": res.valid,
        "output": res.output, "tool_calls": res.tool_calls, "llm_calls": res.llm_calls,
        "tokens": res.tokens, "cached_calls": res.cached_calls, "seconds": res.seconds, "error": res.error,
    }
    return res, record


def _route_event(node: str, to: str, reasons: list[str]) -> dict:
    return {"t": _now(), "type": "route", "from": node, "to": to, "reasons": reasons}


# ---------------- nodes ----------------

def intake_node(state: ClaimState) -> dict:
    res, rec = _run("intake", "initial", state)
    intake = res.output if res.valid else None
    if intake and intake["status"] == "send_back":
        route, why = "sent_back", ["intake: claim cannot be assessed"]
    else:
        route, why = "specialists", ["intake complete"] if intake else ["intake failed; continuing without it"]
    return {"intake": intake, "next": route, "agent_runs": [rec], "events": [rec, _route_event("intake", route, why)]}


def _specialist_node(agent: str):
    def node(state: ClaimState) -> dict:
        res, rec = _run(agent, "initial", state)
        return {"reports": {agent: res.output if res.valid else None}, "agent_runs": [rec], "events": [rec]}
    node.__name__ = f"{agent}_node"
    return node


def check_conflicts_node(state: ClaimState) -> dict:
    _, high = fraud_band()
    reports, round_no = state.get("reports", {}), state.get("challenge_round", 0)
    compatible = state.get("compatible_pairs", [])
    conflicts = routing.open_conflicts(reports, high, compatible)
    if routing.should_trigger_challenge_round(reports, round_no, state["challenge_cap"], high, compatible):
        route, why = "challenge", [f"open conflict: {a} vs {b}" for a, b in conflicts]
    else:
        route = "supervisor"
        why = ([f"challenge cap ({routing.effective_cap(state['challenge_cap'])}) reached with open conflicts: "
                + ", ".join(f"{a} vs {b}" for a, b in conflicts)] if conflicts else ["no open conflicts"])
    return {"next": route, "events": [_route_event("check_conflicts", route, why)]}


def _brief(report: dict | None) -> str:
    if not report:
        return "(no valid report)"
    keep = {k: report[k] for k in ("verdict", "confidence", "evidence", "notes") if k in report}
    return json.dumps(keep, indent=1)


def challenge_node(state: ClaimState) -> dict:
    _, high = fraud_band()
    reports = dict(state["reports"])
    round_no = state.get("challenge_round", 0) + 1
    pairs = routing.open_conflicts(reports, high, state.get("compatible_pairs", []))

    opponents = defaultdict(list)
    for a, b in pairs:
        opponents[a].append(b)
        opponents[b].append(a)

    before = {a: (reports[a] or {}).get("verdict") for a in opponents}
    updates, records = {}, []
    for agent, others in opponents.items():   # everyone answers the same snapshot of the others
        context = prompts.CHALLENGE.format(
            round_no=round_no, own=_brief(reports[agent]),
            others="\n\n".join(f"{o.upper()} AGENT:\n{_brief(reports[o])}" for o in others))
        res, rec = _run(agent, f"challenge-{round_no}", state, context=context, challenge=True)
        records.append(rec)
        if res.valid:          # an invalid challenge answer keeps the previous report
            updates[agent] = res.output

    merged = {**reports, **updates}
    compatible = list(state.get("compatible_pairs", []))
    log = []
    for pair in pairs:
        outcome = routing.pair_outcome_after_challenge(pair, merged, high)
        if outcome == "compatible":
            compatible.append(list(pair))
        log.append({
            "round": round_no, "pair": list(pair), "outcome": outcome,
            "verdicts_before": {a: before[a] for a in pair},
            "verdicts_after": {a: (merged[a] or {}).get("verdict") for a in pair},
            "responses": {a: (merged[a] or {}).get("challenge_response") for a in pair},
        })
    event = {"t": _now(), "type": "challenge_round", "round": round_no, "pairs": log}
    return {"reports": updates, "challenge_round": round_no, "compatible_pairs": compatible,
            "challenge_log": log, "agent_runs": records, "events": records + [event]}


def _team_context(state: ClaimState) -> str:
    lines = []
    for c in state.get("challenge_log", []):
        lines.append(f"Challenge round {c['round']}: {c['pair'][0]} vs {c['pair'][1]} -> {c['outcome']} "
                     f"(verdicts {c['verdicts_before']} -> {c['verdicts_after']})")
    for r in state.get("rework_log", []):
        lines.append(f"Rework of {r['agent']}: verdict {r['verdict_before']} -> {r['verdict_after']} ({r['reason']})")
    done = [a for a, n in state.get("rework_counts", {}).items() if n >= routing.MAX_REWORK_PER_AGENT]
    if done:
        lines.append(f"Already reworked (asking again escalates the claim): {', '.join(done)}")
    return "TEAM HISTORY:\n" + "\n".join(lines) if lines else ""


def supervisor_node(state: ClaimState) -> dict:
    reports = {"intake": state.get("intake") or {"error": "intake report unavailable"}}
    for a in routing.SPECIALISTS:
        reports[a] = state["reports"].get(a) or {"error": f"{a} report unavailable (agent failed)"}
    res, rec = _run("supervisor", "decision", state, reports=reports, context=_team_context(state) or None)
    supervisor = res.output if res.valid else None
    route, reasons = routing.next_after_supervisor({**state, "supervisor": supervisor}, fraud_band())
    return {"supervisor": supervisor, "next": route, "agent_runs": [rec],
            "events": [rec, _route_event("supervisor", route, reasons)],
            **({"escalation_reasons": reasons} if route == "escalate" else {})}


def rework_node(state: ClaimState) -> dict:
    sup = state["supervisor"]
    agent, reason = sup["rework_agent"], sup.get("rework_reason") or "re-check your report"
    own = state.get("intake") if agent == "intake" else state["reports"].get(agent)
    context = prompts.REWORK.format(reason=reason, own=_brief(own) if agent != "intake" else json.dumps(own))
    res, rec = _run(agent, "rework", state, context=context)
    counts = {**state.get("rework_counts", {}), agent: state.get("rework_counts", {}).get(agent, 0) + 1}
    out = res.output if res.valid else own        # failed rework keeps the previous report
    log = {"agent": agent, "reason": reason, "verdict_before": (own or {}).get("verdict", (own or {}).get("status")),
           "verdict_after": (out or {}).get("verdict", (out or {}).get("status")), "valid": res.valid}
    update = {"intake": out} if agent == "intake" else {"reports": {agent: out}}
    return {**update, "rework_counts": counts, "rework_log": [log], "agent_runs": [rec],
            "events": [rec, {"t": _now(), "type": "rework", **log}]}


def escalate_node(state: ClaimState) -> dict:
    return {"outcome": "escalated", "final_decision": None,
            "events": [{"t": _now(), "type": "terminal", "outcome": "escalated",
                        "reasons": state.get("escalation_reasons", [])}]}


def finalize_node(state: ClaimState) -> dict:
    decision = state["supervisor"]["decision"]
    return {"outcome": "final", "final_decision": decision,
            "events": [{"t": _now(), "type": "terminal", "outcome": "final", "decision": decision}]}


def sent_back_node(state: ClaimState) -> dict:
    return {"outcome": "sent_back", "final_decision": None,
            "events": [{"t": _now(), "type": "terminal", "outcome": "sent_back"}]}


# ---------------- graph ----------------

def build_graph(parallel: bool | None = None):
    if parallel is None:
        parallel = os.getenv("PARALLEL_SPECIALISTS", "0") == "1"
    g = StateGraph(ClaimState)
    g.add_node("intake", intake_node)
    for a in routing.SPECIALISTS:
        g.add_node(a, _specialist_node(a))
    g.add_node("check_conflicts", check_conflicts_node)
    g.add_node("challenge", challenge_node)
    g.add_node("supervisor", supervisor_node)
    g.add_node("rework", rework_node)
    g.add_node("escalate", escalate_node)
    g.add_node("finalize", finalize_node)
    g.add_node("sent_back", sent_back_node)

    g.add_edge(START, "intake")
    if parallel:
        g.add_conditional_edges("intake", lambda s: list(routing.SPECIALISTS) if s["next"] == "specialists" else "sent_back",
                                list(routing.SPECIALISTS) + ["sent_back"])
        for a in routing.SPECIALISTS:
            g.add_edge(a, "check_conflicts")
    else:
        g.add_conditional_edges("intake", lambda s: s["next"], {"specialists": "policy", "sent_back": "sent_back"})
        g.add_edge("policy", "damage")
        g.add_edge("damage", "fraud")
        g.add_edge("fraud", "check_conflicts")

    g.add_conditional_edges("check_conflicts", lambda s: s["next"], {"challenge": "challenge", "supervisor": "supervisor"})
    g.add_edge("challenge", "check_conflicts")
    g.add_conditional_edges("supervisor", lambda s: s["next"],
                            {"rework": "rework", "escalate": "escalate", "final": "finalize"})
    g.add_edge("rework", "supervisor")
    for terminal in ("escalate", "finalize", "sent_back"):
        g.add_edge(terminal, END)
    return g.compile()
