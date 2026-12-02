"""Agent-level metrics: reliability, Fraud agent alone, explanation accuracy (number grounding)."""
from src.eval.agent_metrics import (_grounded, explanation_accuracy, explanation_numbers, fraud_agent_alone,
                                    reliability)


def trace(cid, fraud_verdict="ok", valid=True, error=None, tool_ok=True, explanation=""):
    run = {"type": "agent_run", "agent": "fraud", "phase": "initial", "valid": valid, "error": error,
           "tool_calls": [{"tool": "score_fraud", "ok": tool_ok}]}
    return {"claim_id": cid, "events": [run],
            "state": {"reports": {"fraud": {"verdict": fraud_verdict}}, "supervisor": {"explanation": explanation}}}


def test_reliability_separates_model_and_infrastructure_failures():
    r = reliability([trace("A"), trace("B", valid=False, error="invalid report after retry: x"),
                     trace("C", valid=False, error="LLM call failed: ServerError: 504 DEADLINE_EXCEEDED", tool_ok=False)])
    assert r == {"agent_runs": 3, "broken_reports": 1, "infra_failures": 1, "tool_calls": 3, "failed_tool_calls": 1}


def test_fraud_agent_alone_scores_its_own_verdict():
    m = fraud_agent_alone([trace("A", "concern"), trace("B", "concern"), trace("C", "ok"), trace("D", "ok")],
                          {"A": 1, "B": 0, "C": 1, "D": 0})
    assert m["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1} and m["precision"] == 0.5


def test_explanation_numbers_are_typed_and_skip_ids_and_dates():
    nums = explanation_numbers("Score 0.932, $7,000,000 umbrella, 31.6% above, rule LIM-2 on 2015-01-30, 2 of 5.")
    assert nums == [(0.932, "plain", 3), (7000000.0, "money", 0), (31.6, "percent", 1)]


def test_grounding_accepts_real_numbers_and_rejects_made_up_ones():
    known = {"money": {53840.0, 45562.0}, "percent": {31.650426, 140.549828}, "plain": {0.9321, 59.1808}}
    assert _grounded(53840, "money", 0, known) and _grounded(0.932, "plain", 3, known)
    assert _grounded(31.6, "percent", 1, known) and _grounded(140.5, "percent", 1, known)   # cut off, not rounded
    assert not _grounded(53900, "money", 0, known) and not _grounded(0.871, "plain", 3, known)
    assert not _grounded(42.0, "percent", 1, known)


def test_explanation_accuracy_flags_invented_amounts():
    known = {"money": {500.0, 53840.0}, "percent": set(), "plain": set()}
    m = explanation_accuracy([trace("A", explanation="Pay $53,840 after the $500 deductible."),
                              trace("B", explanation="Pay $61,000 after the $500 deductible.")],
                             known_for=lambda cid: known)
    assert m["numbers_checked"] == 4 and m["explanations_fully_grounded"] == 1
    assert m["ungrounded_examples"] == {"B": [61000.0]}
