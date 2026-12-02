"""Phase 1, step 2: clean the raw claims, engineer features, and split.

Outputs (data/processed/):
    claims_clean.csv          all 1,000 cleaned claims (human-readable, not encoded)
    train.csv / val.csv / test.csv   stratified 70/15/15 split

Encoding/scaling is NOT done here: it is fit on the training split only, inside the
model pipeline (src/ml/train_classifier.py), so no information leaks from val/test.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "insurance_claims.csv"
OUT = ROOT / "data" / "processed"
SEED = 42

# Columns that identify a claim/person but carry no generalisable signal.
ID_COLUMNS = ["policy_number", "insured_zip", "incident_location"]


def load_raw(path: Path = RAW) -> pd.DataFrame:
    # keep_default_na=False: the dataset uses the literal string "None" in
    # authorities_contacted to mean "no authorities contacted" -- a real category,
    # not a missing value. Pandas would otherwise turn it into NaN.
    df = pd.read_csv(path, keep_default_na=False)
    # Some copies of this file have an empty trailing column ("_c39").
    df = df.loc[:, ~df.columns.str.startswith("_c")]
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.insert(0, "claim_id", [f"C{i:04d}" for i in range(len(df))])
    df = df.drop(columns=[c for c in ID_COLUMNS if c in df.columns])

    # "?" is the dataset's placeholder for unknown -> make it an explicit category.
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    df[obj_cols] = df[obj_cols].replace("?", "unknown")
    # Rename the literal "None" so no CSV reader can mistake it for a missing value.
    df["authorities_contacted"] = df["authorities_contacted"].replace("None", "none_contacted")

    df["policy_bind_date"] = pd.to_datetime(df["policy_bind_date"])
    df["incident_date"] = pd.to_datetime(df["incident_date"])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["claim_to_premium_ratio"] = df["total_claim_amount"] / df["policy_annual_premium"]
    df["days_policy_to_incident"] = (df["incident_date"] - df["policy_bind_date"]).dt.days
    df["injury_share"] = np.where(
        df["total_claim_amount"] > 0, df["injury_claim"] / df["total_claim_amount"], 0.0
    )
    return df


def synthesize_filed_date(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """The dataset has no filed date. Synthesize one: ~85% filed 0-25 days after the
    incident, ~15% filed late (26-60 days). Random and independent of fraud_reported,
    so it is used only for the Policy Agent's timeliness rule, never as a model feature.
    """
    rng = np.random.default_rng(seed)
    late = rng.random(len(df)) < 0.15
    delay = np.where(late, rng.integers(26, 61, len(df)), rng.integers(0, 26, len(df)))
    df = df.copy()
    df["filed_date"] = df["incident_date"] + pd.to_timedelta(delay, unit="D")
    df["days_incident_to_filed"] = delay
    return df


def split(df: pd.DataFrame, seed: int = SEED):
    train, temp = train_test_split(
        df, test_size=0.30, stratify=df["fraud_reported"], random_state=seed
    )
    val, test = train_test_split(
        temp, test_size=0.50, stratify=temp["fraud_reported"], random_state=seed
    )
    return train, val, test


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = synthesize_filed_date(engineer_features(clean(load_raw())))
    df.to_csv(OUT / "claims_clean.csv", index=False)

    train, val, test = split(df)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(OUT / f"{name}.csv", index=False)
        rate = (part["fraud_reported"] == "Y").mean()
        print(f"{name:5s}: {len(part):4d} claims, fraud rate {rate:.1%}")
    print(f"columns: {df.shape[1]}")


if __name__ == "__main__":
    main()
