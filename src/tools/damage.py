"""Typical-range deviation tool: are the claimed amounts normal for this kind of incident?

Reference ranges (10th-90th percentile) come from training-split claims with the same
incident_type and incident_severity. If that group is too small, it falls back to
incident_type only.
"""
from functools import lru_cache

from src.tools.claim_store import training_claims

COMPONENTS = ["injury_claim", "property_claim", "vehicle_claim", "total_claim_amount"]
MIN_GROUP = 20


@lru_cache(maxsize=1)
def _train():
    return training_claims(with_label=False)


def typical_range_deviation(claim: dict) -> dict:
    df = _train()
    group = df[(df["incident_type"] == claim["incident_type"])
               & (df["incident_severity"] == claim["incident_severity"])]
    basis = f"{claim['incident_type']} / {claim['incident_severity']}"
    if len(group) < MIN_GROUP:
        group = df[df["incident_type"] == claim["incident_type"]]
        basis = f"{claim['incident_type']} (all severities; too few same-severity claims)"

    components = {}
    for c in COMPONENTS:
        p10, med, p90 = group[c].quantile([0.1, 0.5, 0.9])
        value = claim[c]
        position = "above typical range" if value > p90 else "below typical range" if value < p10 else "within typical range"
        components[c] = {
            "claimed": value,
            "typical_p10": round(float(p10)),
            "typical_median": round(float(med)),
            "typical_p90": round(float(p90)),
            "deviation_from_median_pct": round(100 * (value - med) / med, 1) if med else None,
            "position": position,
        }

    return {
        "compared_against": basis,
        "n_reference_claims": int(len(group)),
        "components": components,
        "any_above_range": any(v["position"] == "above typical range" for v in components.values()),
    }
