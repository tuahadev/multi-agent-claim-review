"""Evaluation metrics on hand-made data."""
from src.eval.metrics import collaboration_metrics, consistency_metrics, decision_metrics, tool_choice_metrics


def row(label, decision, escalated=False):
    return {"claim_id": "C", "label": label, "decision": decision, "escalated": escalated}


def test_decision_metrics_mapping_and_escalation():
    rows = [row(1, "investigate"), row(1, "reject"), row(1, "approve"), row(0, "approve"),
            row(0, "investigate"), row(1, None, escalated=True), row(0, None, escalated=True)]
    m = decision_metrics(rows)
    s = m["strict_escalated_excluded"]
    assert s["n"] == 5 and s["confusion"] == {"tp": 2, "fp": 1, "fn": 1, "tn": 1}
    assert s["precision"] == round(2 / 3, 3) and s["recall"] == round(2 / 3, 3)
    assert m["escalation_rate"] == round(2 / 7, 3) and m["fraud_rate_among_escalated"] == 0.5
    f = m["escalation_counted_as_flag"]
    assert f["n"] == 7 and f["confusion"]["tp"] == 3 and f["confusion"]["fp"] == 2


def _trace(cid, fraud_tools, damage_tools, outcome="final", decision="investigate", challenge_log=None):
    def run(agent, tools):
        return {"type": "agent_run", "agent": agent, "phase": "initial", "valid": True,
                "tool_calls": [{"tool": t, "ok": True} for t in tools], "error": None}
    return {"claim_id": cid, "outcome": outcome, "final_decision": decision, "escalation_reasons": [],
            "challenge_rounds": 1 if challenge_log else 0, "reworks": [],
            "state": {"intake": {"red_flags": []}, "challenge_log": challenge_log or [],
                      "reports": {"policy": {"verdict": "ok"}, "damage": {"verdict": "ok"}, "fraud": {"verdict": "ok"}}},
            "events": [run("intake", ["validate_fields"]), run("policy", ["check_limits"]),
                       run("damage", damage_tools), run("fraud", fraud_tools)]}


def test_tool_choice_checks_fraud_evidence_policy_and_damage_rule():
    traces = [
        _trace("A", ["score_fraud"], ["typical_range_deviation"]),                                     # low, ok
        _trace("B", ["score_fraud", "explain_fraud_score"], ["typical_range_deviation"]),              # uncertain, missed
        _trace("C", ["score_fraud", "explain_fraud_score", "find_similar_fraud_cases"],
               ["typical_range_deviation", "find_similar_claims"]),                                    # uncertain, ok
    ]
    facts = {"A": {"fraud_band": "low", "any_above_range": False, "incident_type": "X", "intake_red_flags": []},
             "B": {"fraud_band": "uncertain", "any_above_range": True, "incident_type": "X", "intake_red_flags": []},
             "C": {"fraud_band": "uncertain", "any_above_range": True, "incident_type": "Y", "intake_red_flags": []}}
    m = tool_choice_metrics(traces, facts)
    assert m["fraud"]["required_met"] == 2 and m["fraud"]["required_missed"] == 1
    assert m["damage"]["rule_followed_rate"] == round(2 / 3, 3)     # B skipped lookup despite above range
    assert m["first_tool_correct"]["fraud_ok"] == 3


def test_collaboration_detects_changed_outcome():
    log = [{"round": 1, "pair": ["policy", "damage"], "outcome": "resolved",
            "verdicts_before": {"policy": "ok", "damage": "concern"}, "verdicts_after": {"policy": "ok", "damage": "ok"}}]
    with_c = [_trace("A", [], [], decision="approve", challenge_log=log)]
    without = {"A": _trace("A", [], [], decision="investigate")}
    m = collaboration_metrics(with_c, without)
    assert m["agent_verdict_changes_in_challenges"] == 1
    assert m["final_outcome_changed_by_challenge"] == [{"claim_id": "A", "with": "approve", "without": "investigate"}]


def test_consistency():
    a, b = _trace("A", [], []), _trace("A", [], [], decision="approve")
    m = consistency_metrics({"A": [a, a, a], "B": [a, b]})
    assert m["identical_final_outcome"] == 1 and m["identical_rate"] == 0.5


def test_failure_kind_and_consistency_excludes_server_failures():
    from src.eval.metrics import failure_kind
    assert failure_kind("LLM call failed: ServerError: 504 DEADLINE_EXCEEDED.") == "server"
    assert failure_kind("LLM call failed: RuntimeError: Cannot send a request, as the client has been closed") == "connection"
    assert failure_kind("invalid report after retry: 'x' is a required property") == "model"
    assert failure_kind("LLM call failed: ReadError: [WinError 10054] connection forcibly closed") == "connection"
    assert failure_kind(None) is None
    ok = _trace("A", [], [])
    broken = _trace("A", [], [], outcome="escalated", decision=None)
    broken["events"].append({"type": "agent_run", "agent": "supervisor", "phase": "decision", "valid": False,
                             "tool_calls": [], "error": "LLM call failed: ServerError: 504 DEADLINE_EXCEEDED"})
    m = consistency_metrics({"A": [ok, ok, broken]})
    assert m["identical_rate"] == 0.0 and m["runs_with_server_failure"] == 1
    assert m["excluding_server_failures"]["identical_rate"] == 1.0


def test_request_documents_is_not_a_fraud_flag():
    m = decision_metrics([row(0, "request_documents"), row(1, "request_documents"), row(1, "investigate")])
    assert m["strict_escalated_excluded"]["confusion"] == {"tp": 1, "fp": 0, "fn": 1, "tn": 1}
