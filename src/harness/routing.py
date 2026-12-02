"""Routing rules as small pure functions (spec §5), unit-tested in tests/test_routing.py.

Nothing here calls an LLM. These functions read agent reports / state and decide what
the harness does next, so the system's conditional behavior can be verified directly.
"""
from itertools import combinations

LEVEL = {"ok": 0, "concern": 1, "reject": 2}
STRONG = {"medium", "high"}
SPECIALISTS = ("policy", "damage", "fraud")
HARD_MAX_CHALLENGE_ROUNDS = 2      # safety rail: no configuration can exceed this
MAX_REWORK_PER_AGENT = 1


def effective_cap(configured: int) -> int:
    return max(0, min(configured, HARD_MAX_CHALLENGE_ROUNDS))


def agents_disagree(a: dict | None, b: dict | None) -> bool:
    """Verdicts two levels apart (ok vs reject), or one level apart with both at least
    medium confidence. A missing report (agent failure) never counts as disagreement."""
    if not a or not b:
        return False
    gap = abs(LEVEL[a["verdict"]] - LEVEL[b["verdict"]])
    return gap == 2 or (gap == 1 and a["confidence"] in STRONG and b["confidence"] in STRONG)


def fraud_risk_high(fraud: dict | None, high_threshold: float) -> bool:
    return bool(fraud) and fraud.get("fraud_score", 0) > high_threshold


def disagreeing_pairs(reports: dict, high_threshold: float) -> list[tuple[str, str]]:
    """Pairs of specialists whose reports conflict. A high fraud score also pairs the
    Fraud Agent with any agent that said `ok`, whatever the confidence levels."""
    pairs = {p for p in combinations(SPECIALISTS, 2) if agents_disagree(reports.get(p[0]), reports.get(p[1]))}
    if fraud_risk_high(reports.get("fraud"), high_threshold):
        for other in ("policy", "damage"):
            if (reports.get(other) or {}).get("verdict") == "ok":
                pairs.add((other, "fraud"))
    return sorted(pairs, key=lambda p: (SPECIALISTS.index(p[0]), SPECIALISTS.index(p[1])))


def open_conflicts(reports: dict, high_threshold: float, compatible: list) -> list[tuple[str, str]]:
    """Disagreeing pairs not already accepted as compatible (different areas, both valid)."""
    settled = {tuple(p) for p in compatible}
    return [p for p in disagreeing_pairs(reports, high_threshold) if p not in settled]


def should_trigger_challenge_round(reports: dict, round_no: int, cap: int, high_threshold: float,
                                   compatible: list) -> bool:
    return round_no < effective_cap(cap) and bool(open_conflicts(reports, high_threshold, compatible))


def pair_outcome_after_challenge(pair: tuple[str, str], reports: dict, high_threshold: float) -> str:
    """resolved: no longer disagree. conflict: someone held and says the findings contradict.
    compatible: both held, and neither claims a contradiction."""
    if pair not in disagreeing_pairs(reports, high_threshold):
        return "resolved"
    responses = {(reports.get(a) or {}).get("challenge_response") for a in pair}
    return "conflict" if "held_conflict" in responses else "compatible"


def escalation_reasons(state: dict, fraud_band: tuple[float, float]) -> list[str]:
    """Hard signals computed by the harness. Any reason => human escalation. The
    Supervisor's own recommendation is one extra reason; it can never remove the others."""
    reasons = []
    reports = state.get("reports", {})
    low, high = fraud_band

    for agent in SPECIALISTS:
        if reports.get(agent) is None:
            reasons.append(f"{agent} agent produced no valid report")
    if state.get("intake") is None:
        reasons.append("intake agent produced no valid report")

    if state.get("challenge_round", 0) > 0:
        for a, b in open_conflicts(reports, high, state.get("compatible_pairs", [])):
            reasons.append(f"unresolved conflict between {a} and {b} after "
                           f"{state['challenge_round']} challenge round(s)")

    sup = state.get("supervisor")
    if sup is None:
        reasons.append("supervisor produced no valid decision")
        return reasons

    fraud, policy = reports.get("fraud") or {}, reports.get("policy") or {}
    paying = sup["decision"] in ("approve", "request_documents")   # both end in payment
    label = "approval" if sup["decision"] == "approve" else "document request"
    if paying and fraud.get("verdict") in ("concern", "reject"):
        reasons.append(f"{label} despite the fraud agent's concern")
    if paying and policy.get("verdict") == "reject":
        reasons.append(f"{label} despite the policy agent finding the claim not covered")
    if sup["decision"] == "reject" and policy.get("verdict") != "reject" and fraud.get("fraud_score", 0) <= high:
        reasons.append("rejection with no coverage ground and no high fraud score")
    if sup.get("recommend_escalation"):
        reasons.append("supervisor recommended escalation: " + (sup.get("escalation_reason") or "no reason given"))
    return reasons


def next_after_supervisor(state: dict, fraud_band: tuple[float, float]) -> tuple[str, list[str]]:
    """-> ("rework" | "escalate" | "final", reasons). Rework comes first (it may close the
    gap); asking twice for the same agent means rework failed, which escalates."""
    sup = state.get("supervisor")
    if sup and sup.get("rework_agent", "none") != "none":
        agent = sup["rework_agent"]
        if state.get("rework_counts", {}).get(agent, 0) < MAX_REWORK_PER_AGENT:
            return "rework", [f"supervisor asked {agent} to re-check: {sup.get('rework_reason', '')}"]
        reasons = [f"rework of {agent} did not close the gap"] + escalation_reasons(state, fraud_band)
        return "escalate", reasons
    reasons = escalation_reasons(state, fraud_band)
    return ("escalate", reasons) if reasons else ("final", [])
