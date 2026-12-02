"""Output schemas (JSON Schema) for every agent's `submit_report`.

Policy, Damage and Fraud share a common core (verdict / confidence / evidence) so the
harness can detect disagreement mechanically. `tools_called` is NOT here: the harness
records actual tool calls itself rather than trusting the agent's account.
"""
from copy import deepcopy

VERDICT = {"type": "string", "enum": ["ok", "concern", "reject"],
           "description": "ok = no problem found; concern = needs review or something is off; reject = should not be paid"}
CONFIDENCE = {"type": "string", "enum": ["low", "medium", "high"]}
EVIDENCE = {"type": "array", "minItems": 1, "items": {"type": "string"},
            "description": "Short, specific facts or tool results supporting the verdict. Cite rule IDs and numbers."}


def _specialist(extra: dict, required_extra: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "verdict": VERDICT,
            "confidence": CONFIDENCE,
            "evidence": EVIDENCE,
            **extra,
            "notes": {"type": "string"},
        },
        "required": ["verdict", "confidence", "evidence", *required_extra],
    }


INTAKE = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["complete", "send_back"],
                   "description": "send_back only if an error makes the claim impossible to assess"},
        "summary": {"type": "string", "description": "2-4 sentence factual summary of the claim"},
        "anomalies": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "field": {"type": "string"},
                    "value": {"type": "string"},
                    "classification": {"type": "string", "enum": ["expected", "data_error", "red_flag"]},
                    "reason": {"type": "string"},
                },
                "required": ["field", "classification", "reason"],
            },
        },
        "red_flags": {"type": "array", "items": {"type": "string"},
                      "description": "Red flags to forward to the other agents, one sentence each"},
    },
    "required": ["status", "summary", "anomalies", "red_flags"],
}

POLICY = _specialist({
    "rules_cited": {"type": "array", "items": {"type": "string"}, "description": "Policy rule IDs, e.g. LIM-2"},
    "payable_amount": {"type": "number", "description": "Payable after limits/deductible (from check_limits), or -1 if not checked"},
    "documentation_required": {"type": "array", "items": {"type": "string"}},
}, ["rules_cited"])

DAMAGE = _specialist({
    "inflated_components": {"type": "array", "items": {"type": "string", "enum": [
        "injury_claim", "property_claim", "vehicle_claim", "total_claim_amount"]}},
}, ["inflated_components"])

FRAUD = _specialist({
    "fraud_score": {"type": "number", "description": "Score from score_fraud"},
    "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
    "key_factors": {"type": "array", "items": {"type": "string"}},
}, ["fraud_score", "risk_level"])

SUPERVISOR = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["approve", "investigate", "reject"]},
        "confidence": CONFIDENCE,
        "explanation": {"type": "string",
                        "description": "Plain-language explanation for a claims manager, 3-6 sentences, citing evidence"},
        "key_reasons": {"type": "array", "minItems": 1, "items": {"type": "string"}},
        "rework_agent": {"type": "string", "enum": ["none", "intake", "policy", "damage", "fraud"],
                         "description": "Agent to send back for rework, or none"},
        "rework_reason": {"type": "string", "description": "What exactly the agent must re-check (empty if none)"},
        "recommend_escalation": {"type": "boolean"},
        "escalation_reason": {"type": "string"},
    },
    "required": ["decision", "confidence", "explanation", "key_reasons", "rework_agent", "recommend_escalation"],
}

# v2: `request_documents` = legitimate claim, payment on hold until a required document arrives.
SUPERVISOR_V2 = deepcopy(SUPERVISOR)
SUPERVISOR_V2["properties"]["decision"] = {
    "type": "string", "enum": ["approve", "request_documents", "investigate", "reject"]}
SUPERVISOR_V2["properties"]["documents_requested"] = {
    "type": "array", "items": {"type": "string"},
    "description": "Documents the insured must provide, with rule IDs (only for request_documents)"}


CHALLENGE_RESPONSE = {
    "type": "string",
    "enum": ["revised", "held_conflict", "held_compatible"],
    "description": "revised = you changed your verdict; held_conflict = you keep your verdict and the other "
                   "agent's conclusion contradicts yours; held_compatible = you keep your verdict and both "
                   "conclusions can be true at once (they concern different aspects of the claim)",
}


def with_challenge(schema: dict) -> dict:
    """Same report schema plus the required challenge_response field (challenge rounds only)."""
    s = deepcopy(schema)
    s["properties"]["challenge_response"] = CHALLENGE_RESPONSE
    s["required"] = [*s["required"], "challenge_response"]
    return s


SINGLE = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["approve", "investigate", "reject"]},
        "confidence": CONFIDENCE,
        "explanation": {"type": "string"},
        "key_reasons": {"type": "array", "minItems": 1, "items": {"type": "string"}},
    },
    "required": ["decision", "confidence", "explanation", "key_reasons"],
}
