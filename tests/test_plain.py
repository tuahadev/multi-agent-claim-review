"""Plain-language agent summaries: correct facts, no jargon."""
import json
import re

import pytest

from src.paths import ROOT
from src.ui.plain import _factors, plain_findings

TRACES = ROOT / "results" / "traces" / "test_v2"
JARGON = re.compile(r"\b(?:DEF|COV|LIM|DOC|DEC)-\d|SHAP|score_fraud|check_limits|search_policy|"
                    r"typical_range|find_similar|held_compatible|validate_fields|percentile")


def findings(cid):
    return {i["title"].split(":")[0]: i for i in plain_findings(json.loads((TRACES / f"{cid}.json").read_text()))}


def text(item):
    return " ".join([item["headline"], *item["points"]])


@pytest.mark.parametrize("cid", sorted(p.stem for p in TRACES.glob("C*.json"))[:20])
def test_no_jargon_and_every_agent_explained(cid):
    f = findings(cid)
    assert {"Intake agent", "Policy agent", "Damage agent", "Fraud agent", "Supervisor"} <= set(f)
    for item in f.values():
        assert not JARGON.search(text(item)), (cid, item)


def test_facts_match_the_claim():
    f = findings("C0008")
    assert "lower than usual" in text(f["Damage agent"])                      # $27,700 is below the usual range
    assert "53 days after the accident" in text(f["Policy agent"])
    assert "after the $500 deductible)" in text(f["Policy agent"])            # deductible is not "above limits"
    assert "ask the customer for missing documents" in text(f["Supervisor"])
    c = findings("C0183")
    assert "$2,880 that is above the policy's limits" in text(c["Policy agent"])
    assert "93 out of 100" in text(c["Fraud agent"]) and "$7,000,000" in text(c["Fraud agent"])


def test_changed_mind_reported_once_in_discussion():
    d = findings("C0431")["Discussion between agents"]
    assert sum("Fraud changed its mind (concern → ok)" in p for p in d["points"]) == 1
    assert "changed its mind (concern → ok)" in text(findings("C0431")["Fraud agent"])


def test_factor_parsing_handles_both_formats():
    up, down = _factors(["insured_hobbies = cross-fit (+3.107 SHAP)", "age = 60 (SHAP -0.744)",
                         "claim_to_premium_ratio = 59.18 (SHAP +0.291)"])
    assert up == ["the policyholder's hobby (cross-fit)",
                  "how big the claim is compared with the yearly premium (59 times the yearly premium)"]
    assert down == ["the policyholder's age (60)"]


from src.ui.plain import plain_why  # noqa: E402


def load(cid):
    return json.loads((TRACES / f"{cid}.json").read_text())


def test_why_is_plain_for_every_saved_run():
    for p in list((ROOT / "results" / "traces").glob("*_v2/C*.json")):
        why = plain_why(json.loads(p.read_text()))
        assert why and not JARGON.search(why), (p.stem, why)


def test_why_matches_the_decision():
    assert plain_why(load("C0431")).startswith("Everything checks out") and "$53,840" in plain_why(load("C0431"))
    assert "written explanation" in plain_why(load("C0008")) and "53 days" in plain_why(load("C0008"))
    assert "investigator" in plain_why(load("C0183")) and "93 out of 100" in plain_why(load("C0183"))
    assert "rejected" in plain_why(json.loads((ROOT / "results" / "traces" / "val_v2" / "C0166.json").read_text()))


def test_why_for_escalation_names_the_safety_reason():
    tr = load("C0431")
    tr = {**tr, "outcome": "escalated", "escalation_reasons": ["approval despite the fraud agent's concern"]}
    why = plain_why(tr)
    assert "a person will make the final call" in why and "Fraud agent was worried" in why


def test_every_agent_lists_its_tools_in_plain_words():
    f = findings("C0431")
    assert f["Fraud agent"]["tools"][0].startswith("score_fraud")          # real tool name ...
    assert "scores how risky the claim looks" in f["Fraud agent"]["tools"][0]  # ... plus what it does
    assert any(t.startswith("check_limits") for t in f["Policy agent"]["tools"])
    assert f["Supervisor"]["tools"] == ["No tools: it reads the other agents' reports."]
