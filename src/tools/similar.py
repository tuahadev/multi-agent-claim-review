"""Similar-claims lookups over the TRAINING split only (no test leakage).

- find_similar_claims: for the Damage Agent. Matches on what HAPPENED (incident
  characteristics), not on the amounts, then shows what those claims were for, so an
  inflated claim does not get matched to other inflated claims.
- find_similar_fraud_cases: for the Fraud Agent. Matches on the broader claim profile and
  reports how those historical cases turned out. Labels shown are of OTHER past claims,
  never the claim under review, which is always excluded from its own neighbours.
"""
from functools import lru_cache

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.tools.claim_store import LABEL, training_claims

DAMAGE_FEATURES = {
    "cat": ["incident_type", "incident_severity", "collision_type", "property_damage"],
    "num": ["number_of_vehicles_involved", "bodily_injuries", "auto_year", "witnesses"],
}
FRAUD_FEATURES = {
    "cat": ["incident_type", "incident_severity", "collision_type", "authorities_contacted",
            "police_report_available", "property_damage"],
    "num": ["total_claim_amount", "injury_share", "claim_to_premium_ratio",
            "months_as_customer", "days_policy_to_incident", "witnesses", "bodily_injuries"],
}
AMOUNTS = ["injury_claim", "property_claim", "vehicle_claim", "total_claim_amount"]


def _build(features):
    train = training_claims(with_label=True).reset_index(drop=True)
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), features["cat"]),
        ("num", StandardScaler(), features["num"]),
    ])
    X = prep.fit_transform(train)
    return prep, X, train


@lru_cache(maxsize=1)
def _damage_index():
    return _build(DAMAGE_FEATURES)


@lru_cache(maxsize=1)
def _fraud_index():
    return _build(FRAUD_FEATURES)


def _neighbours(index, claim, k, same_as=()):
    """k nearest training claims, excluding the claim itself. `same_as` lists fields that
    must match exactly (falls back to fewer fields if too few candidates remain)."""
    prep, X, train = index
    pool = train["claim_id"] != claim["claim_id"]
    for n in range(len(same_as), -1, -1):
        mask = pool.copy()
        for f in same_as[:n]:
            mask &= train[f] == claim[f]
        if mask.sum() >= k:
            break
    cand = mask.to_numpy().nonzero()[0]
    q = prep.transform(pd.DataFrame([claim]))
    nn = NearestNeighbors(n_neighbors=k).fit(X[cand])
    dist, idx = nn.kneighbors(q)
    return [(train.iloc[cand[i]], d) for i, d in zip(idx[0], dist[0])]


def find_similar_claims(claim: dict, k: int = 5) -> dict:
    rows = _neighbours(_damage_index(), claim, k, same_as=("incident_type", "incident_severity"))
    similar = [{
        "claim_id": r["claim_id"],
        "incident_type": r["incident_type"],
        "incident_severity": r["incident_severity"],
        "vehicles": int(r["number_of_vehicles_involved"]),
        **{a: int(r[a]) for a in AMOUNTS},
        "distance": round(float(d), 3),
    } for r, d in rows]
    medians = {a: int(sorted(s[a] for s in similar)[len(similar) // 2]) for a in AMOUNTS}
    return {
        "matched_on": DAMAGE_FEATURES["cat"] + DAMAGE_FEATURES["num"],
        "similar_claims": similar,
        "median_of_similar": medians,
        "this_claim": {a: claim[a] for a in AMOUNTS},
    }


def find_similar_fraud_cases(claim: dict, k: int = 5) -> dict:
    rows = _neighbours(_fraud_index(), claim, k)
    cases = [{
        "claim_id": r["claim_id"],
        "incident_type": r["incident_type"],
        "incident_severity": r["incident_severity"],
        "total_claim_amount": int(r["total_claim_amount"]),
        "police_report_available": r["police_report_available"],
        "outcome": "fraud" if r[LABEL] == "Y" else "not fraud",
        "distance": round(float(d), 3),
    } for r, d in rows]
    n_fraud = sum(c["outcome"] == "fraud" for c in cases)
    return {
        "matched_on": FRAUD_FEATURES["cat"] + FRAUD_FEATURES["num"],
        "similar_past_cases": cases,
        "fraud_among_similar": f"{n_fraud} of {len(cases)}",
        "base_rate_note": "about 25% of all past claims were fraud",
    }
