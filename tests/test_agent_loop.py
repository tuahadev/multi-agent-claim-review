"""Agent loop safety rails, tested with a scripted fake LLM (no API calls)."""
from google.genai import types

from src.agents import llm

SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["ok", "concern"]}},
          "required": ["verdict"]}


def call(name, **args):
    return types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))])


def script(monkeypatch, turns):
    """Make the 'model' reply with these turns, in order."""
    turns = iter(turns)
    monkeypatch.setattr(llm, "_generate", lambda system, contents, decls: (next(turns), 10, False))


def run(tools=("check_limits",), max_steps=6):
    return llm.run_agent_loop("test", "sys", "task", list(tools), SCHEMA, max_steps=max_steps)


def test_tool_then_valid_report(monkeypatch):
    script(monkeypatch, [call("check_limits", claim_id="C0001"), call("submit_report", verdict="ok")])
    r = run()
    assert r.valid and r.output == {"verdict": "ok"}
    assert [t["tool"] for t in r.tool_calls] == ["check_limits"] and r.tool_calls[0]["ok"]
    assert r.llm_calls == 2 and r.tokens == 20


def test_invalid_report_gets_exactly_one_retry(monkeypatch):
    script(monkeypatch, [call("submit_report", verdict="maybe"), call("submit_report", verdict="concern")])
    assert run().output == {"verdict": "concern"}

    script(monkeypatch, [call("submit_report", verdict="maybe"), call("submit_report", verdict="nope")])
    r = run()
    assert not r.valid and r.output is None and "after retry" in r.error


def test_tool_outside_agent_toolset_is_refused(monkeypatch):
    script(monkeypatch, [call("score_fraud", claim_id="C0001"), call("submit_report", verdict="ok")])
    r = run(tools=["check_limits"])
    assert r.valid and not r.tool_calls[0]["ok"] and "not available" in r.tool_calls[0]["error"]


def test_bad_tool_args_become_feedback_not_crash(monkeypatch):
    script(monkeypatch, [call("check_limits", claim_id="bad"), call("submit_report", verdict="ok")])
    r = run()
    assert r.valid and not r.tool_calls[0]["ok"]


def test_step_limit_stops_endless_tool_calls(monkeypatch):
    script(monkeypatch, [call("check_limits", claim_id="C0001")] * 20)
    r = run(max_steps=3)
    assert not r.valid and "step limit" in r.error
    assert r.llm_calls <= 5


def test_llm_failure_is_reported_not_raised(monkeypatch):
    def boom(*a):
        raise RuntimeError("quota exhausted")
    monkeypatch.setattr(llm, "_generate", boom)
    r = run()
    assert not r.valid and "quota exhausted" in r.error
