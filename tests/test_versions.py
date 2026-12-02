"""SYSTEM_VERSION switch: v1 reproduces the Phase 5 system, v2 adds request_documents."""
import pytest

from src.agents import agents, prompts, schemas
from src.paths import policy_file, system_version
from src.tools.policy_rag import load_rules, search_policy


def _dec1(version, monkeypatch):
    monkeypatch.setenv("SYSTEM_VERSION", version)
    return next(r["text"] for r in load_rules() if r["rule_id"] == "DEC-1")


def test_policy_versions(monkeypatch):
    assert "Request documents" in _dec1("v2", monkeypatch)
    assert "Request documents" not in _dec1("v1", monkeypatch)
    v1_ids = [r["rule_id"] for r in load_rules()]
    monkeypatch.setenv("SYSTEM_VERSION", "v2")
    assert [r["rule_id"] for r in load_rules()] == v1_ids     # only DEC-1's text differs


def test_search_uses_versioned_index(monkeypatch):
    monkeypatch.setenv("SYSTEM_VERSION", "v1")
    v1 = next(r for r in search_policy("possible outcomes of a claim decision", k=50)["results"] if r["rule_id"] == "DEC-1")
    monkeypatch.setenv("SYSTEM_VERSION", "v2")
    v2 = next(r for r in search_policy("possible outcomes of a claim decision", k=50)["results"] if r["rule_id"] == "DEC-1")
    assert "Request documents" in v2["text"] and "Request documents" not in v1["text"]


def test_bad_version_rejected(monkeypatch):
    monkeypatch.setenv("SYSTEM_VERSION", "v3")
    with pytest.raises(ValueError):
        system_version()


@pytest.mark.parametrize("version, prompt, schema", [
    ("v1", prompts.SUPERVISOR, schemas.SUPERVISOR), ("v2", prompts.SUPERVISOR_V2, schemas.SUPERVISOR_V2)])
def test_supervisor_prompt_and_schema_follow_version(monkeypatch, version, prompt, schema):
    seen = {}
    def fake_loop(agent, system, task, tools, output_schema, max_steps=6):
        seen.update(system=system, schema=output_schema)
    monkeypatch.setenv("SYSTEM_VERSION", version)
    monkeypatch.setattr(agents, "run_agent_loop", fake_loop)
    agents.run_supervisor("C0113", {"policy": {"verdict": "ok"}})
    assert seen["system"] is prompt and seen["schema"] is schema
    decisions = schema["properties"]["decision"]["enum"]
    assert ("request_documents" in decisions) == (version == "v2")


def test_fraud_prompt_follows_version(monkeypatch):
    seen = {}
    monkeypatch.setattr(agents, "run_agent_loop", lambda agent, system, *a, **k: seen.setdefault(agent, system))
    monkeypatch.setenv("SYSTEM_VERSION", "v1"); agents.run_fraud("C0113")
    v1 = seen.pop("fraud")
    monkeypatch.setenv("SYSTEM_VERSION", "v2"); agents.run_fraud("C0113")
    assert v1 is prompts.FRAUD and seen["fraud"] is prompts.FRAUD_V2
