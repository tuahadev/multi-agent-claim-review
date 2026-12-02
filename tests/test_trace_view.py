"""UI helpers: story steps, flow diagram and timeline built from hand-made traces."""
from src.ui import trace_view as V


def run(agent, phase, t, secs, verdict=None, tools=(), valid=True, **out):
    o = None if not valid else {"verdict": verdict, "confidence": "high", "evidence": ["e1"], **out}
    if agent == "intake" and valid:
        o = {"status": "complete", "red_flags": ["f"], **out}
    return {"t": t, "type": "agent_run", "agent": agent, "phase": phase, "valid": valid, "output": o,
            "tool_calls": [{"tool": x, "ok": True} for x in tools], "llm_calls": 2, "tokens": 100,
            "cached_calls": 0, "seconds": secs, "error": None if valid else "LLM call failed: boom"}


def route(frm, to, reasons=()):
    return {"t": 0, "type": "route", "from": frm, "to": to, "reasons": list(reasons)}


def trace_with_challenge():
    events = [
        run("intake", "initial", 110, 10, tools=["validate_fields"]),
        route("intake", "specialists", ["intake complete"]),
        run("policy", "initial", 140, 30, "concern", ["check_limits", "search_policy", "search_policy"]),
        run("damage", "initial", 130, 20, "ok", ["typical_range_deviation"]),
        run("fraud", "initial", 135, 25, "ok", ["score_fraud"]),
        route("check_conflicts", "challenge", ["open conflict: policy vs damage"]),
        run("policy", "challenge-1", 170, 25, "concern", ["check_limits"], challenge_response="held_compatible"),
        run("damage", "challenge-1", 165, 20, "ok", [], challenge_response="held_compatible"),
        {"t": 171, "type": "challenge_round", "round": 1, "pairs": [
            {"round": 1, "pair": ["policy", "damage"], "outcome": "compatible"}]},
        route("check_conflicts", "supervisor", ["no open conflicts"]),
        {**run("supervisor", "decision", 180, 8), "output": {"decision": "request_documents",
                                                             "key_reasons": ["DOC-1 late filing"]}},
        route("supervisor", "final"),
        {"t": 181, "type": "terminal", "outcome": "final", "decision": "request_documents"},
    ]
    return {"claim_id": "C0008", "outcome": "final", "final_decision": "request_documents", "events": events}


def test_steps_cover_every_event_in_plain_words():
    tr = trace_with_challenge()
    st = V.steps(tr)
    assert len(st) == len(tr["events"])
    assert st[0]["title"].startswith("Intake agent checks the data")
    assert "check_limits, search_policy ×2" in st[2]["title"]
    assert "answers the challenge" in st[6]["title"] and "held_compatible" in st[6]["text"]
    assert st[8]["text"] == "policy vs damage: compatible"
    assert st[-1]["title"] == "Finished: Request documents before paying"


def test_flow_dot_marks_path_verdicts_and_challenge():
    dot = V.flow_dot(trace_with_challenge())
    assert dot.startswith("digraph") and dot.rstrip().endswith("}")
    assert "Policy agent\\n! concern · 4 tools" in dot          # 3 initial + 1 challenge tool call
    assert "Damage agent\\n✓ ok" in dot
    assert 'challenged: compatible' in dot
    assert '"conflicts" -> "challenge" [label="1 conflict(s)"' in dot
    assert "Supervisor\\n📄 request_documents" in dot
    # paths not taken stay grey and dashed
    assert '"escalated" [label="Human\\nreviewer", shape=box, color="#c4c4c4"' in dot
    assert '"supervisor" -> "rework" [color="#c4c4c4", style=dashed' in dot


def test_flow_dot_replays_partially():
    tr = trace_with_challenge()
    early = V.flow_dot(tr, upto=2)            # intake done, routed, policy finished
    assert "Damage agent\\nwaiting" in early and "Policy agent\\n! concern" in early
    assert '"supervisor" [label="👔 Supervisor", shape=box, color="#c4c4c4"' in early
    assert "penwidth=3" in early              # the agent that just ran is highlighted


def test_failed_agent_shown_as_failed():
    tr = trace_with_challenge()
    tr["events"][4] = run("fraud", "initial", 135, 25, valid=False)
    assert "Fraud agent\\n✗ failed" in V.flow_dot(tr)
    assert V.steps(tr)[4]["title"] == "Fraud agent failed"


def test_timeline_rows_start_at_zero_and_keep_parallel_overlap():
    rows = V.timeline_rows(trace_with_challenge())
    assert rows[0] == {**rows[0], "agent": "Intake", "start": 0.0, "end": 10.0}
    spec = {r["agent"]: r for r in rows if r["phase"] == "initial" and r["agent"] != "Intake"}
    assert spec["Policy"]["start"] == spec["Damage"]["start"] == spec["Fraud"]["start"] == 10.0
    assert {r["phase"] for r in rows} == {"initial", "challenge", "decision"}


def test_exported_traces_load():
    labels = V.available_run_sets()
    assert labels, "results/traces should hold exported runs"
    claims = V.list_claims(labels[0])
    tr = V.load_trace(labels[0], claims[0])
    assert V.flow_dot(tr).startswith("digraph") and len(V.steps(tr)) == len(tr["events"])


def test_agent_summary_cards():
    tr = trace_with_challenge()
    tr["events"][7] = run("damage", "challenge-1", 165, 20, "concern", [], challenge_response="revised")
    cards = {c["agent"]: c for c in V.agent_summary(tr)}
    assert cards["policy"]["result"] == "concern" and cards["policy"]["tools"] == 4 and cards["policy"]["runs"] == 2
    assert cards["damage"]["first"] == "ok" and cards["damage"]["result"] == "concern"   # changed its mind
    assert cards["fraud"]["first"] is None                                              # unchanged
    assert cards["supervisor"]["result"] == "request_documents"
    assert cards["intake"]["result"] == "complete"
