"""SHAP explanation for a single claim's fraud score.

This becomes the Fraud Agent's "SHAP explainer" tool in Phase 2. One-hot columns are
folded back into their original field (e.g. all insured_hobbies_* -> insured_hobbies),
so the agent sees "insured_hobbies = chess pushed the score up", not encoder internals.
"""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
DATA = ROOT / "data" / "processed"


@lru_cache(maxsize=1)
def _load():
    pipe = joblib.load(MODELS / "fraud_model.joblib")
    config = json.loads((MODELS / "fraud_config.json").read_text())
    train = pd.read_csv(DATA / "train.csv", keep_default_na=False)
    background = pipe.named_steps["prep"].transform(train.drop(columns=config["excluded_columns"]))
    model = pipe.named_steps["model"]
    if config["model"] == "logistic_regression":
        explainer = shap.LinearExplainer(model, background)
    else:
        explainer = shap.TreeExplainer(model, background)
    return pipe, config, explainer


def _source_field(encoded_name: str, fields: list[str]) -> str:
    # "cat__insured_hobbies_chess" -> "insured_hobbies"; "num__age" -> "age"
    name = encoded_name.split("__", 1)[1]
    return max((f for f in fields if name == f or name.startswith(f + "_")), key=len)


def explain_claim(claim: dict, top_k: int = 5) -> dict:
    pipe, config, explainer = _load()
    fields = config["categorical_features"] + config["numeric_features"]
    row = pd.DataFrame([{f: claim[f] for f in fields}])
    encoded = pipe.named_steps["prep"].transform(row)
    values = np.asarray(explainer.shap_values(encoded)).reshape(-1)
    names = pipe.named_steps["prep"].get_feature_names_out()

    per_field: dict[str, float] = {}
    for n, v in zip(names, values):
        f = _source_field(n, fields)
        per_field[f] = per_field.get(f, 0.0) + float(v)

    ranked = sorted(per_field.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
    return {
        "fraud_score": round(float(pipe.predict_proba(row)[0, 1]), 3),
        "top_factors": [
            {
                "feature": f,
                "value": claim[f],
                "direction": "raises risk" if v > 0 else "lowers risk",
                "shap": round(v, 3),
            }
            for f, v in ranked
        ],
    }


if __name__ == "__main__":
    val = pd.read_csv(DATA / "val.csv", keep_default_na=False)
    example = val.iloc[0].to_dict()
    example.pop("fraud_reported")  # the explainer never needs, or sees, the label
    print(json.dumps(explain_claim(example), indent=2, default=str))
