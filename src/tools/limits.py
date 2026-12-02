"""Limits checker tool: claimed amounts vs. deductible, sub-limits and liability limits.

Numbers come from policy/limits.json, which mirrors policy/policy_rules.md (LIM-1..5).
"""
import json
from functools import lru_cache

import pandas as pd

from src.paths import POLICY


@lru_cache(maxsize=1)
def _limits() -> dict:
    return json.loads((POLICY / "limits.json").read_text())


def vehicle_acv(auto_year: int, incident_year: int) -> float:
    cfg = _limits()["vehicle_acv"]
    age = max(incident_year - auto_year, 0)
    return max(cfg["base_value"] * (1 - cfg["annual_depreciation"]) ** age, cfg["minimum"])


def check_limits(claim: dict) -> dict:
    cfg = _limits()
    checks = []
    incident_year = pd.Timestamp(claim["incident_date"]).year

    # LIM-2 vehicle ACV cap
    acv = round(vehicle_acv(claim["auto_year"], incident_year))
    vehicle = claim["vehicle_claim"]
    over = max(vehicle - acv, 0)
    needs_appraisal = vehicle > acv * (1 + cfg["vehicle_acv"]["appraisal_excess_ratio"])
    checks.append({
        "rule": "LIM-2", "check": "vehicle_claim <= actual cash value",
        "claimed": vehicle, "limit": acv, "passed": over == 0, "excess_not_payable": over,
        "note": "exceeds ACV by >25%: independent appraisal required" if needs_appraisal else "",
    })

    # LIM-3 medical payments sub-limit
    med_cap = cfg["medical_sublimit"][claim["policy_csl"]]
    injury = claim["injury_claim"]
    med_over = max(injury - med_cap, 0)
    checks.append({
        "rule": "LIM-3", "check": "injury_claim <= medical payments sub-limit",
        "claimed": injury, "limit": med_cap, "passed": med_over == 0, "excess_not_payable": med_over,
    })

    # LIM-4 bodily injury liability (per accident), LIM-5 umbrella on top
    per_person, per_accident = (int(x) * 1000 for x in claim["policy_csl"].split("/"))
    umbrella = claim["umbrella_limit"]
    checks.append({
        "rule": "LIM-4/LIM-5", "check": "total exposure <= liability limit + umbrella",
        "claimed": claim["total_claim_amount"], "limit": per_accident + max(umbrella, 0),
        "passed": claim["total_claim_amount"] <= per_accident + max(umbrella, 0),
        "note": "umbrella_limit is negative: data error (LIM-5)" if umbrella < 0 else
                f"per-person limit {per_person}, per-accident {per_accident}",
    })

    # LIM-1 deductible, applied after the caps
    deductible = claim["policy_deductable"]
    covered = claim["total_claim_amount"] - over - med_over
    payable = max(covered - deductible, 0)
    checks.append({
        "rule": "LIM-1", "check": "deductible applied",
        "deductible": deductible, "passed": claim["total_claim_amount"] > deductible,
    })

    return {
        "claimed_total": claim["total_claim_amount"],
        "payable_after_limits": payable,
        "not_payable": claim["total_claim_amount"] - payable,
        "all_within_limits": all(c["passed"] for c in checks),
        "needs_appraisal": needs_appraisal,
        "checks": checks,
    }
