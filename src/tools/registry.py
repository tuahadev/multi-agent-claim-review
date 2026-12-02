"""Tool registry: name, description, input schema and implementation for every tool.

Agents refer to claims by `claim_id`; the registry resolves it through claim_store,
which strips the fraud label. `execute_tool` validates arguments against the schema,
runs the tool, and always returns {"ok": bool, "result" | "error": ...}; it never raises,
so a bad tool call becomes feedback the agent can react to rather than a crash.
"""
from typing import Any, Callable

import jsonschema

from src.tools.claim_store import get_claim
from src.tools.damage import typical_range_deviation
from src.tools.fraud import explain_score, score_claim
from src.tools.limits import check_limits
from src.tools.policy_rag import search_policy
from src.tools.reference import lookup_reference
from src.tools.similar import find_similar_claims, find_similar_fraud_cases
from src.tools.validator import validate_fields

CLAIM_ID = {"type": "string", "pattern": "^C[0-9]{4}$", "description": "Claim ID, e.g. C0042"}


def _claim_schema(extra: dict | None = None, required_extra: list | None = None) -> dict:
    return {
        "type": "object",
        "properties": {"claim_id": CLAIM_ID, **(extra or {})},
        "required": ["claim_id", *(required_extra or [])],
        "additionalProperties": False,
    }


TOOLS: dict[str, dict[str, Any]] = {
    "validate_fields": {
        "description": "Run data-quality checks on a claim: missing fields, unknown values, out-of-range "
                       "numbers, components that don't sum to the total, impossible date order. Reports "
                       "problems with a severity (error/warning/info); does not judge suspiciousness.",
        "input_schema": _claim_schema(),
        "fn": lambda claim_id: validate_fields(get_claim(claim_id)),
    },
    "lookup_reference": {
        "description": "Look up what a claim field means (per the policy) and how common each value is in "
                       "past claims, optionally for one incident type. Use to judge whether an unusual or "
                       "unknown value is routine or rare.",
        "input_schema": {
            "type": "object",
            "properties": {
                "field": {"type": "string", "description": "Claim field name, e.g. police_report_available"},
                "incident_type": {"type": "string", "enum": ["Single Vehicle Collision", "Multi-vehicle Collision",
                                                             "Vehicle Theft", "Parked Car"]},
            },
            "required": ["field"],
            "additionalProperties": False,
        },
        "fn": lookup_reference,
    },
    "check_limits": {
        "description": "Compare a claim's amounts against the policy's deductible, vehicle actual-cash-value cap, "
                       "medical payments sub-limit, and liability/umbrella limits. Returns each check, the "
                       "payable amount, and whether an independent appraisal is required.",
        "input_schema": _claim_schema(),
        "fn": lambda claim_id: check_limits(get_claim(claim_id)),
    },
    "search_policy": {
        "description": "Semantic search over the written policy rules. Returns whole rules with their IDs "
                       "(e.g. DOC-2) to cite. Use for coverage, documentation, filing-deadline and review rules "
                       "that the limits checker does not cover.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 3, "description": "What you need to know, in plain words"},
                "k": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "fn": search_policy,
    },
    "typical_range_deviation": {
        "description": "Compare each claimed amount (injury, property, vehicle, total) with the typical range "
                       "(10th-90th percentile) of past claims with the same incident type and severity.",
        "input_schema": _claim_schema(),
        "fn": lambda claim_id: typical_range_deviation(get_claim(claim_id)),
    },
    "find_similar_claims": {
        "description": "Find past claims with a similar incident (type, severity, collision, vehicles, injuries, "
                       "car age) and show what they claimed. Matching ignores amounts, so it is a fair "
                       "benchmark for whether this claim's amounts are inflated.",
        "input_schema": _claim_schema({"k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5}}),
        "fn": lambda claim_id, k=5: find_similar_claims(get_claim(claim_id), k),
    },
    "score_fraud": {
        "description": "Run the trained fraud classifier. Returns a fraud score (0-1) and its band: low, "
                       "uncertain or high. In the uncertain band the score alone is not reliable.",
        "input_schema": _claim_schema(),
        "fn": lambda claim_id: score_claim(get_claim(claim_id)),
    },
    "explain_fraud_score": {
        "description": "Explain the fraud score with SHAP: which claim fields pushed the score up or down, and "
                       "by how much.",
        "input_schema": _claim_schema({"top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5}}),
        "fn": lambda claim_id, top_k=5: explain_score(get_claim(claim_id), top_k),
    },
    "find_similar_fraud_cases": {
        "description": "Find the most similar past claims by overall profile and report how many turned out "
                       "to be fraud. About 25% of all past claims were fraud, for comparison.",
        "input_schema": _claim_schema({"k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5}}),
        "fn": lambda claim_id, k=5: find_similar_fraud_cases(get_claim(claim_id), k),
    },
}


def tool_spec(name: str) -> dict:
    """Name/description/schema in the shape LLM tool-calling APIs expect."""
    t = TOOLS[name]
    return {"name": name, "description": t["description"], "input_schema": t["input_schema"]}


def execute_tool(name: str, args: dict | None) -> dict:
    if name not in TOOLS:
        return {"ok": False, "error": f"unknown tool '{name}'. Available: {sorted(TOOLS)}"}
    args = args or {}
    try:
        jsonschema.validate(args, TOOLS[name]["input_schema"])
    except jsonschema.ValidationError as e:
        return {"ok": False, "error": f"invalid arguments for {name}: {e.message}"}
    try:
        fn: Callable = TOOLS[name]["fn"]
        return {"ok": True, "result": fn(**args)}
    except KeyError as e:
        return {"ok": False, "error": f"{name} failed: {e}"}
    except Exception as e:  # tool bug or bad data: report, don't crash the agent loop
        return {"ok": False, "error": f"{name} failed: {type(e).__name__}: {e}"}
