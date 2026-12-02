"""Data lookup tool: field definitions and how common each value is in past claims.

Helps the Intake Agent decide whether an odd value is a routine data gap or worth
forwarding as a red flag (e.g. "how often is police_report_available unknown for
Multi-vehicle Collisions?"). Statistics come from the training split only and never
include the fraud label.
"""
from functools import lru_cache

from src.tools.claim_store import training_claims

DEFINITIONS = {
    "injury_claim": "Medical expenses of the insured and passengers in the insured vehicle (first-party). See policy DEF-1.",
    "property_claim": "Insured's own personal property damaged in or attached to the vehicle (first-party). See DEF-1.",
    "vehicle_claim": "Repair/replacement cost of the insured vehicle. Capped at actual cash value (LIM-2).",
    "total_claim_amount": "Sum of injury_claim + property_claim + vehicle_claim.",
    "bodily_injuries": "Number of THIRD-PARTY people injured. Independent of injury_claim (DEF-2).",
    "property_damage": "Whether THIRD-PARTY property was damaged. Independent of property_claim (DEF-2).",
    "police_report_available": "Whether a police report exists. Required for theft (DOC-2) and injury_claim > $15,000 (DOC-3).",
    "authorities_contacted": "Which authority was contacted at the scene; 'none_contacted' means none.",
    "collision_type": "Point of impact. Expected 'unknown' for Vehicle Theft and Parked Car (DEF-3).",
    "incident_severity": "Adjuster's first severity rating: Trivial, Minor, Major Damage, or Total Loss.",
    "witnesses": "Number of witnesses at the scene.",
    "policy_csl": "Bodily injury liability limits per person/per accident, in $1000s (LIM-4).",
    "policy_deductable": "Deductible subtracted once per claim (LIM-1).",
    "umbrella_limit": "Excess liability coverage above policy_csl limits (LIM-5). Never negative.",
    "filed_date": "Date the claim was reported. Must be within 30 days of incident (DOC-1).",
    "days_policy_to_incident": "Days from policy bind date to incident. Under 60 triggers new-policy review (COV-3).",
}


@lru_cache(maxsize=1)
def _train():
    return training_claims(with_label=False)


def lookup_reference(field: str, incident_type: str | None = None) -> dict:
    df = _train()
    if field not in df.columns:
        return {"field": field, "error": f"unknown field; known fields include {sorted(DEFINITIONS)}"}
    if incident_type:
        df = df[df["incident_type"] == incident_type]

    col = df[field]
    out = {
        "field": field,
        "definition": DEFINITIONS.get(field, "No definition recorded."),
        "scope": f"past claims, incident_type = {incident_type}" if incident_type else "all past claims",
        "n_claims": int(len(df)),
    }
    if col.dtype == object or str(col.dtype).startswith("str"):
        shares = col.value_counts(normalize=True).round(3)
        out["value_shares"] = shares.head(12).to_dict()
        out["unknown_share"] = float(shares.get("unknown", 0.0))
    else:
        q = col.quantile([0.1, 0.5, 0.9]).round(2)
        out["p10_median_p90"] = [float(q[0.1]), float(q[0.5]), float(q[0.9])]
        out["min_max"] = [float(col.min()), float(col.max())]
    return out
