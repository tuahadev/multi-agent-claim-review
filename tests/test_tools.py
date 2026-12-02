"""Phase 2: every tool tested standalone, before any LLM touches it."""
import pandas as pd
import pytest

from src.paths import DATA
from src.tools import claim_store
from src.tools.damage import typical_range_deviation
from src.tools.fraud import explain_score, score_claim
from src.tools.limits import check_limits, vehicle_acv
from src.tools.narrative import generate_narrative
from src.tools.reference import lookup_reference
from src.tools.registry import TOOLS, execute_tool, tool_spec
from src.tools.similar import find_similar_claims, find_similar_fraud_cases
from src.tools.validator import validate_fields

ALL = pd.read_csv(DATA / "claims_clean.csv", keep_default_na=False)
TRAIN_IDS = set(pd.read_csv(DATA / "train.csv", usecols=["claim_id"])["claim_id"])
TEST_IDS = sorted(set(pd.read_csv(DATA / "test.csv", usecols=["claim_id"])["claim_id"]))


def claim(cid):
    return claim_store.get_claim(cid)


def first_id(mask) -> str:
    return ALL.loc[mask, "claim_id"].iloc[0]


# ---------- guardrails ----------

def test_claim_store_never_returns_label():
    for cid in ALL["claim_id"]:
        assert "fraud_reported" not in claim(cid)


def test_unknown_claim_raises():
    with pytest.raises(KeyError):
        claim("C9999")


def test_similar_lookups_use_train_only_and_exclude_self():
    for cid in TEST_IDS[:10] + sorted(TRAIN_IDS)[:10]:
        c = claim(cid)
        for result, key in [(find_similar_claims(c), "similar_claims"),
                            (find_similar_fraud_cases(c), "similar_past_cases")]:
            ids = {r["claim_id"] for r in result[key]}
            assert ids <= TRAIN_IDS, "neighbour from outside the training split"
            assert cid not in ids, "claim matched to itself (would leak its own label)"
            assert len(ids) == 5


# ---------- validator ----------

def test_validator_flags_policy_bound_after_incident():
    cid = first_id(ALL["days_policy_to_incident"] < 0)
    out = validate_fields(claim(cid))
    assert not out["valid"]
    assert any(i["field"] == "incident_date" and i["severity"] == "error" for i in out["issues"])


def test_validator_flags_negative_umbrella():
    cid = first_id(ALL["umbrella_limit"] < 0)
    out = validate_fields(claim(cid))
    assert any(i["field"] == "umbrella_limit" for i in out["issues"])


def test_validator_treats_unknown_collision_on_theft_as_expected():
    cid = first_id((ALL["incident_type"] == "Vehicle Theft") & (ALL["collision_type"] == "unknown"))
    issues = [i for i in validate_fields(claim(cid))["issues"] if i["field"] == "collision_type"]
    assert issues and issues[0]["severity"] == "info"


def test_validator_catches_sum_mismatch_and_missing():
    c = claim(TEST_IDS[0])
    c["total_claim_amount"] += 1
    del c["witnesses"]
    out = validate_fields(c)
    problems = {i["field"]: i["problem"] for i in out["issues"]}
    assert "total_claim_amount" in problems and problems["witnesses"] == "missing"


def test_clean_claims_are_mostly_valid():
    valid = sum(validate_fields(claim(cid))["valid"] for cid in ALL["claim_id"])
    assert valid >= 990  # only a handful of genuine data errors in the dataset


# ---------- reference lookup ----------

def test_reference_lookup_categorical_and_numeric():
    r = lookup_reference("police_report_available", "Multi-vehicle Collision")
    assert 0 < r["unknown_share"] < 1 and "DOC-3" in r["definition"]
    r = lookup_reference("total_claim_amount")
    assert r["p10_median_p90"][0] < r["p10_median_p90"][2]
    assert "error" in lookup_reference("not_a_field")
    assert "error" in lookup_reference("fraud_reported")  # label is not a reference field


# ---------- limits ----------

def test_vehicle_acv_formula():
    assert vehicle_acv(2015, 2015) == 95000
    assert vehicle_acv(2005, 2015) == pytest.approx(95000 * 0.96 ** 10)
    assert vehicle_acv(1900, 2015) == 5000


def test_limits_flags_vehicle_over_acv_and_computes_payable():
    acv = ALL.apply(lambda r: vehicle_acv(r.auto_year, 2015), axis=1)
    cid = first_id(ALL["vehicle_claim"] > acv * 1.3)
    out = check_limits(claim(cid))
    lim2 = next(c for c in out["checks"] if c["rule"] == "LIM-2")
    assert not lim2["passed"] and out["needs_appraisal"]
    c = claim(cid)
    assert out["payable_after_limits"] <= c["total_claim_amount"] - c["policy_deductable"]


def test_limits_clean_claim_payable_is_total_minus_deductible():
    for cid in ALL["claim_id"]:
        out = check_limits(claim(cid))
        if out["all_within_limits"]:
            c = claim(cid)
            assert out["payable_after_limits"] == c["total_claim_amount"] - c["policy_deductable"]
            return
    pytest.fail("no claim within all limits")


# ---------- damage ----------

def test_typical_range_deviation():
    out = typical_range_deviation(claim(TEST_IDS[0]))
    assert out["n_reference_claims"] >= 20
    for comp in out["components"].values():
        assert comp["typical_p10"] <= comp["typical_median"] <= comp["typical_p90"]


def test_similar_claims_match_incident_not_amount():
    c = claim(TEST_IDS[0])
    out = find_similar_claims(c)
    assert "total_claim_amount" not in out["matched_on"]
    assert all(s["incident_type"] == c["incident_type"]
               and s["incident_severity"] == c["incident_severity"] for s in out["similar_claims"])


# ---------- fraud ----------

def test_score_band_consistent():
    for cid in TEST_IDS[:20]:
        s = score_claim(claim(cid))
        low, high = s["uncertain_band"]
        expected = "low" if s["fraud_score"] < low else "high" if s["fraud_score"] > high else "uncertain"
        assert s["band"] == expected


def test_explain_matches_score():
    c = claim(TEST_IDS[0])
    e = explain_score(c, top_k=3)
    assert e["fraud_score"] == score_claim(c)["fraud_score"]
    assert len(e["top_factors"]) == 3
    assert all(f["feature"] in c for f in e["top_factors"])


# ---------- narrative ----------

def test_narrative_restates_fields_without_label():
    c = claim(TEST_IDS[0])
    text = generate_narrative(c)
    assert f"${c['total_claim_amount']:,.0f}" in text
    assert "fraud" not in text.lower()


# ---------- registry ----------

def test_every_tool_has_spec_and_runs():
    cid = TEST_IDS[0]
    sample_args = {"lookup_reference": {"field": "witnesses"}, "search_policy": {"query": "theft documentation"}}
    for name in TOOLS:
        spec = tool_spec(name)
        assert spec["description"] and spec["input_schema"]["type"] == "object"
        out = execute_tool(name, sample_args.get(name, {"claim_id": cid}))
        assert out["ok"], (name, out)


def test_registry_rejects_bad_calls_without_raising():
    assert not execute_tool("no_such_tool", {})["ok"]
    assert not execute_tool("check_limits", {})["ok"]                       # missing claim_id
    assert not execute_tool("check_limits", {"claim_id": "42"})["ok"]       # bad format
    assert not execute_tool("check_limits", {"claim_id": "C9999"})["ok"]    # unknown claim
    assert not execute_tool("check_limits", {"claim_id": "C0001", "x": 1})["ok"]  # extra arg
