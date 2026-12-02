"""Field validator tool: deterministic data-quality checks on one claim.

Reports problems; it does not judge whether they are suspicious. That judgment
(benign data gap vs. red flag) is the Intake Agent's job.
"""
import pandas as pd

REQUIRED = [
    "months_as_customer", "age", "policy_bind_date", "policy_state", "policy_csl",
    "policy_deductable", "policy_annual_premium", "umbrella_limit", "incident_date",
    "incident_type", "collision_type", "incident_severity", "authorities_contacted",
    "incident_state", "incident_city", "incident_hour_of_the_day",
    "number_of_vehicles_involved", "property_damage", "bodily_injuries", "witnesses",
    "police_report_available", "total_claim_amount", "injury_claim", "property_claim",
    "vehicle_claim", "auto_make", "auto_model", "auto_year", "filed_date",
]

RANGES = {
    "age": (16, 100),
    "months_as_customer": (0, 600),
    "incident_hour_of_the_day": (0, 23),
    "number_of_vehicles_involved": (1, 10),
    "bodily_injuries": (0, 10),
    "witnesses": (0, 10),
    "policy_annual_premium": (1, 10_000),
    "umbrella_limit": (0, 100_000_000),
    "total_claim_amount": (1, 1_000_000),
    "injury_claim": (0, 1_000_000),
    "property_claim": (0, 1_000_000),
    "vehicle_claim": (0, 1_000_000),
}

ALLOWED = {
    "policy_deductable": {500, 1000, 2000},
    "policy_csl": {"100/300", "250/500", "500/1000"},
    "incident_type": {"Single Vehicle Collision", "Multi-vehicle Collision", "Vehicle Theft", "Parked Car"},
    "incident_severity": {"Trivial Damage", "Minor Damage", "Major Damage", "Total Loss"},
}

NO_COLLISION_TYPES = {"Vehicle Theft", "Parked Car"}


def _issue(field, value, problem, severity):
    return {"field": field, "value": value, "problem": problem, "severity": severity}


def validate_fields(claim: dict) -> dict:
    issues = []

    for f in REQUIRED:
        if f not in claim or claim[f] in (None, ""):
            issues.append(_issue(f, claim.get(f), "missing", "error"))

    for f, v in claim.items():
        if v == "unknown":
            expected = f == "collision_type" and claim.get("incident_type") in NO_COLLISION_TYPES
            issues.append(_issue(
                f, v,
                "unknown (expected: no collision for this incident type)" if expected
                else "unknown value: information not captured",
                "info" if expected else "warning",
            ))

    for f, (lo, hi) in RANGES.items():
        v = claim.get(f)
        if isinstance(v, (int, float)) and not lo <= v <= hi:
            issues.append(_issue(f, v, f"out of range [{lo}, {hi}]", "error"))

    for f, allowed in ALLOWED.items():
        if f in claim and claim[f] not in allowed:
            issues.append(_issue(f, claim[f], f"not one of {sorted(map(str, allowed))}", "error"))

    parts = [claim.get(k) for k in ("injury_claim", "property_claim", "vehicle_claim")]
    if all(isinstance(p, (int, float)) for p in parts) and isinstance(claim.get("total_claim_amount"), (int, float)):
        if sum(parts) != claim["total_claim_amount"]:
            issues.append(_issue("total_claim_amount", claim["total_claim_amount"],
                                 f"does not equal sum of components ({sum(parts)})", "error"))

    try:
        bind = pd.Timestamp(claim["policy_bind_date"])
        incident = pd.Timestamp(claim["incident_date"])
        filed = pd.Timestamp(claim["filed_date"])
        if incident < bind:
            issues.append(_issue("incident_date", claim["incident_date"],
                                 f"incident is before policy bind date {claim['policy_bind_date']}", "error"))
        if filed < incident:
            issues.append(_issue("filed_date", claim["filed_date"], "filed before the incident", "error"))
        if isinstance(claim.get("auto_year"), int) and claim["auto_year"] > incident.year + 1:
            issues.append(_issue("auto_year", claim["auto_year"], "vehicle newer than incident year", "error"))
    except (KeyError, ValueError, TypeError):
        issues.append(_issue("dates", None, "could not parse policy/incident/filed dates", "error"))

    if claim.get("incident_type") in NO_COLLISION_TYPES and claim.get("collision_type") not in ("unknown", None):
        issues.append(_issue("collision_type", claim["collision_type"],
                             f"collision type set for a {claim['incident_type']} incident", "warning"))

    counts = {s: sum(i["severity"] == s for i in issues) for s in ("error", "warning", "info")}
    return {"valid": counts["error"] == 0, "counts": counts, "issues": issues}
