"""Routing rules (pure functions): the system's conditional behavior, verified directly."""
from src.harness.routing import (
    HARD_MAX_CHALLENGE_ROUNDS, agents_disagree, disagreeing_pairs, effective_cap, escalation_reasons,
    next_after_supervisor, open_conflicts, pair_outcome_after_challenge, should_trigger_challenge_round,
)

BAND = (0.24, 0.80)
HIGH = BAND[1]


def rep(verdict, confidence="high", **kw):
    return {"verdict": verdict, "confidence": confidence, "evidence": ["x"], **kw}


def sup(decision="investigate", rework="none", escalate=False):
    return {"decision": decision, "confidence": "high", "explanation": "e", "key_reasons": ["k"],
            "rework_agent": rework, "rework_reason": "r", "recommend_escalation": escalate}


def state(reports, supervisor=None, **kw):
    return {"intake": {"status": "complete"}, "reports": reports, "supervisor": supervisor, **kw}


ALL_OK = {"policy": rep("ok"), "damage": rep("ok"), "fraud": rep("ok", fraud_score=0.05)}


# ---- disagreement ----

def test_disagree_definition():
    assert agents_disagree(rep("ok", "low"), rep("reject", "low"))           # two levels apart
    assert agents_disagree(rep("ok", "medium"), rep("concern", "high"))      # one level, both confident
    assert not agents_disagree(rep("ok", "low"), rep("concern", "high"))     # one level, one unsure
    assert not agents_disagree(rep("concern"), rep("concern"))
    assert not agents_disagree(None, rep("reject"))                          # failed agent != disagreement


def test_high_fraud_score_pairs_fraud_with_ok_agents():
    reports = {"policy": rep("ok", "low"), "damage": rep("concern", "low"),
               "fraud": rep("concern", "low", fraud_score=0.9)}
    assert disagreeing_pairs(reports, HIGH) == [("policy", "fraud")]
    reports["fraud"]["fraud_score"] = 0.5
    assert disagreeing_pairs(reports, HIGH) == []


# ---- challenge rounds ----

def test_challenge_triggers_only_on_open_conflict_and_under_cap():
    reports = {**ALL_OK, "damage": rep("concern")}
    assert should_trigger_challenge_round(reports, 0, 1, HIGH, [])
    assert not should_trigger_challenge_round(reports, 1, 1, HIGH, [])        # cap reached
    assert not should_trigger_challenge_round(ALL_OK, 0, 2, HIGH, [])          # nothing to argue about
    compatible = [["policy", "damage"], ["damage", "fraud"]]
    assert not should_trigger_challenge_round(reports, 0, 2, HIGH, compatible)


def test_cap_can_never_exceed_hard_max():
    assert effective_cap(99) == HARD_MAX_CHALLENGE_ROUNDS == 2
    reports = {**ALL_OK, "damage": rep("concern")}
    assert not should_trigger_challenge_round(reports, 2, 99, HIGH, [])


def test_pair_outcome_after_challenge():
    pair = ("policy", "damage")
    assert pair_outcome_after_challenge(pair, {**ALL_OK}, HIGH) == "resolved"
    held = {**ALL_OK, "policy": rep("ok", challenge_response="held_compatible"),
            "damage": rep("concern", challenge_response="held_compatible")}
    assert pair_outcome_after_challenge(pair, held, HIGH) == "compatible"
    held["damage"]["challenge_response"] = "held_conflict"
    assert pair_outcome_after_challenge(pair, held, HIGH) == "conflict"


# ---- escalation ----

def test_clean_case_is_final():
    assert next_after_supervisor(state(ALL_OK, sup("approve")), BAND) == ("final", [])


def test_unresolved_conflict_escalates():
    reports = {**ALL_OK, "damage": rep("concern")}
    s = state(reports, sup("investigate"), challenge_round=1, compatible_pairs=[])
    route, reasons = next_after_supervisor(s, BAND)
    assert route == "escalate" and any("unresolved conflict" in r for r in reasons)
    s["compatible_pairs"] = [["policy", "damage"], ["damage", "fraud"]]
    assert next_after_supervisor(s, BAND)[0] == "final"


def test_decision_consistency_signals():
    fraud_concern = {**ALL_OK, "fraud": rep("concern", "low", fraud_score=0.5)}
    assert any("despite the fraud" in r for r in escalation_reasons(state(fraud_concern, sup("approve")), BAND))
    weak_reject = escalation_reasons(state(ALL_OK, sup("reject")), BAND)
    assert any("no coverage ground" in r for r in weak_reject)
    covered_reject = {**ALL_OK, "policy": rep("reject")}
    assert escalation_reasons(state(covered_reject, sup("reject")), BAND) == []


def test_supervisor_cannot_cancel_hard_signal():
    reports = {**ALL_OK, "damage": None}                     # an agent failed
    reasons = escalation_reasons(state(reports, sup("investigate", escalate=False)), BAND)
    assert reasons == ["damage agent produced no valid report"]


def test_supervisor_recommendation_is_extra_reason():
    reasons = escalation_reasons(state(ALL_OK, sup("investigate", escalate=True)), BAND)
    assert len(reasons) == 1 and "supervisor recommended" in reasons[0]


# ---- rework ----

def test_rework_once_then_escalate():
    s = state(ALL_OK, sup("investigate", rework="damage"), rework_counts={})
    assert next_after_supervisor(s, BAND)[0] == "rework"
    s["rework_counts"] = {"damage": 1}
    route, reasons = next_after_supervisor(s, BAND)
    assert route == "escalate" and "did not close the gap" in reasons[0]


def test_open_conflicts_respects_compatible_list():
    reports = {**ALL_OK, "damage": rep("concern")}
    assert open_conflicts(reports, HIGH, []) == [("policy", "damage"), ("damage", "fraud")]
    assert open_conflicts(reports, HIGH, [["policy", "damage"]]) == [("damage", "fraud")]


def test_request_documents_is_a_payment_decision():
    # v2: a clean claim waiting for paperwork is final; with a fraud concern it must escalate
    policy_doc = {**ALL_OK, "policy": rep("concern")}
    assert next_after_supervisor(state(policy_doc, sup("request_documents")), BAND) == ("final", [])
    fraud_concern = {**ALL_OK, "fraud": rep("concern", fraud_score=0.7)}
    route, reasons = next_after_supervisor(state(fraud_concern, sup("request_documents")), BAND)
    assert route == "escalate" and any("document request despite the fraud" in r for r in reasons)
