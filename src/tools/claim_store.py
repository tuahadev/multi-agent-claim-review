"""Single access point for claim records used by tools and agents.

GUARDRAIL: the fraud label is removed here, so no tool or agent that loads a claim
through this module can ever see `fraud_reported` for that claim. The only place labels
are exposed is the similar-fraud-case lookup, and only for *other* claims in the
training split (historical cases), never for the claim under review.
"""
import json
from functools import lru_cache

import pandas as pd

from src.paths import DATA

LABEL = "fraud_reported"


@lru_cache(maxsize=1)
def _all_claims() -> pd.DataFrame:
    df = pd.read_csv(DATA / "claims_clean.csv", keep_default_na=False)
    split = {}
    for name in ("train", "val", "test"):
        ids = pd.read_csv(DATA / f"{name}.csv", usecols=["claim_id"])["claim_id"]
        split.update(dict.fromkeys(ids, name))
    df["split"] = df["claim_id"].map(split)
    return df.set_index("claim_id", drop=False)


def get_claim(claim_id: str) -> dict:
    """Claim record as plain JSON-safe types, WITHOUT the fraud label."""
    df = _all_claims()
    if claim_id not in df.index:
        raise KeyError(f"unknown claim_id: {claim_id}")
    record = json.loads(df.loc[claim_id].drop(labels=[LABEL, "split"]).to_json())
    return record


def split_of(claim_id: str) -> str:
    return _all_claims().loc[claim_id, "split"]


def training_claims(with_label: bool = False) -> pd.DataFrame:
    """Training split, used to build reference stats and similarity indexes."""
    df = _all_claims()
    train = df[df["split"] == "train"].drop(columns=["split"])
    return train if with_label else train.drop(columns=[LABEL])
