"""Whole-graph flows with scripted fake agents (no API calls)."""
import pytest

from src.agents.llm import AgentResult
from src.harness import graph as G
from src.harness.run import review_claim


def rep(verdict, confidence="high", **kw):
    return {"verdict": verdict, "confidence": confidence, "evidence": ["x"], **kw}


def sup(decision="approve", rework="none", reason=""):
    return {"decision": decision, "confidence": "high", "explanation": "e", "key_reasons": ["k"],
            "rework_agent": rework, "rework_reason": reason, "recommend_escalation": False}


class Script:
    """Fake agents. `plan[agent]` is a list of outputs returned on successive calls (last repeats).
    None = invalid output (reliability failure)."""

    def __init__(self, plan):
        self.plan, self.calls = plan, []

    def make(self, name):
        def fake(claim_id, intake=None, context=None, challenge=False, reports=None):
            self.calls.append((name, "challenge" if challenge else "rework" if context and "REWORK" in context else "run"))
            outs = self.plan[name]
            n = sum(c[0] == name for c in self.calls) - 1
            out = outs[min(n, len(outs) - 1)]
            return AgentResult(agent=name, output=out, valid=out is not None, llm_calls=1, tokens=10,
                               error=None if out is not None else "invalid")
        return fake


@pytest.fixture
def run(monkeypatch):
    def _run(plan, cap=1, parallel=False):
        script = Script(plan)
        for name in G.AGENTS:
            monkeypatch.setitem(G.AGENTS, name, script.make(name))
        monkeypatch.setenv("CHALLENGE_ROUNDS", str(cap))
        return review_claim("C0113", G.build_graph(parallel=parallel)), script
    return _run


INTAKE_OK = {"status": "complete", "summary": "s", "anomalies": [], "red_flags": []}
AGREE = {"intake": [INTAKE_OK], "policy": [rep("ok")], "damage": [rep("ok")],
         "fraud": [rep("ok", fraud_score=0.05)], "supervisor": [sup("approve")]}


@pytest.mark.parametrize("parallel", [False, True])
def test_agreement_goes_straight_to_final(run, parallel):
    r, s = run(AGREE, parallel=parallel)
    assert r["outcome"] == "final" and r["final_decision"] == "approve"
    assert r["challenge_rounds"] == 0
    assert sorted(c[0] for c in s.calls) == ["damage", "fraud", "intake", "policy", "supervisor"]


def test_send_back_stops_before_specialists(run):
    r, s = run({**AGREE, "intake": [{**INTAKE_OK, "status": "send_back"}]})
    assert r["outcome"] == "sent_back" and [c[0] for c in s.calls] == ["intake"]


def test_disagreement_resolved_by_challenge(run):
    plan = {**AGREE, "damage": [rep("concern"), rep("ok", challenge_response="revised")],
            "policy": [rep("ok"), rep("ok", challenge_response="held_conflict")],
            "fraud": [rep("ok", fraud_score=0.05), rep("ok", fraud_score=0.05, challenge_response="held_conflict")]}
    r, s = run(plan)
    assert r["challenge_rounds"] == 1 and r["outcome"] == "final"
    assert all(p["outcome"] == "resolved" for p in r["state"]["challenge_log"])
    assert ("damage", "challenge") in s.calls


def test_compatible_findings_do_not_escalate(run):
    plan = {**AGREE, "damage": [rep("concern"), rep("concern", challenge_response="held_compatible")],
            "policy": [rep("ok"), rep("ok", challenge_response="held_compatible")],
            "fraud": [rep("ok", fraud_score=0.05), rep("ok", fraud_score=0.05, challenge_response="held_compatible")],
            "supervisor": [sup("investigate")]}
    r, _ = run(plan)
    assert r["outcome"] == "final" and r["final_decision"] == "investigate"


@pytest.mark.parametrize("cap, rounds", [(1, 1), (2, 2), (5, 2)])
def test_held_conflict_escalates_after_cap(run, cap, rounds):
    plan = {**AGREE, "damage": [rep("concern"), rep("concern", challenge_response="held_conflict")],
            "policy": [rep("ok"), rep("ok", challenge_response="held_conflict")],
            "fraud": [rep("ok", fraud_score=0.05), rep("ok", fraud_score=0.05, challenge_response="held_conflict")],
            "supervisor": [sup("investigate")]}
    r, _ = run(plan, cap=cap)
    assert r["challenge_rounds"] == rounds          # never more than the hard max of 2
    assert r["outcome"] == "escalated"
    assert any("unresolved conflict" in x for x in r["escalation_reasons"])


def test_rework_then_final(run):
    plan = {**AGREE, "supervisor": [sup("approve", rework="damage", reason="check vehicle"), sup("approve")]}
    r, s = run(plan)
    assert r["outcome"] == "final" and len(r["reworks"]) == 1
    assert ("damage", "rework") in s.calls and sum(c[0] == "supervisor" for c in s.calls) == 2


def test_repeated_rework_escalates(run):
    plan = {**AGREE, "supervisor": [sup("approve", rework="damage", reason="check vehicle")]}
    r, _ = run(plan)
    assert r["outcome"] == "escalated" and "did not close the gap" in r["escalation_reasons"][0]


def test_failed_agent_escalates_but_supervisor_still_explains(run):
    r, s = run({**AGREE, "fraud": [None], "supervisor": [sup("investigate")]})
    assert r["outcome"] == "escalated"
    assert "fraud agent produced no valid report" in r["escalation_reasons"]
    assert r["supervisor_recommendation"] == "investigate"


def test_every_agent_run_and_route_is_logged(run):
    r, s = run(AGREE)
    types = [e["type"] for e in r["events"]]
    assert types.count("agent_run") == len(s.calls) and types.count("route") == 3 and types[-1] == "terminal"
    assert r["totals"]["llm_calls"] == len(s.calls)


@pytest.mark.parametrize("parallel", [False, True])
def test_streaming_callback_sees_every_event_in_order(monkeypatch, parallel):
    script = Script({**AGREE, "damage": [rep("concern"), rep("concern", challenge_response="held_compatible")],
                     "policy": [rep("ok"), rep("ok", challenge_response="held_compatible")]})
    for name in G.AGENTS:
        monkeypatch.setitem(G.AGENTS, name, script.make(name))
    monkeypatch.setenv("CHALLENGE_ROUNDS", "1")
    seen = []
    r = review_claim("C0113", G.build_graph(parallel=parallel), on_events=seen.extend)
    assert seen == r["events"] and seen[-1]["type"] == "terminal"
    assert r["challenge_rounds"] == 1
