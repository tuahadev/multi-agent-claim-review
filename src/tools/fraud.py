"""Fraud classifier tool + SHAP explainer tool (wrappers around src/ml)."""
import pandas as pd

from src.ml.explain import _load, explain_claim


def score_claim(claim: dict) -> dict:
    pipe, config, _ = _load()
    fields = config["categorical_features"] + config["numeric_features"]
    score = float(pipe.predict_proba(pd.DataFrame([{f: claim[f] for f in fields}]))[0, 1])
    low, high = config["uncertain_band"]["low"], config["uncertain_band"]["high"]
    band = "low" if score < low else "high" if score > high else "uncertain"
    return {
        "fraud_score": round(score, 3),
        "band": band,
        "uncertain_band": [low, high],
        "decision_threshold": config["threshold"],
        "guidance": {
            "low": "Score alone is reliable here; extra evidence optional.",
            "uncertain": "Score is unreliable in this range: gather SHAP and similar-case evidence before committing.",
            "high": "Strong fraud signal; confirm with SHAP explanation.",
        }[band],
    }


def explain_score(claim: dict, top_k: int = 5) -> dict:
    return explain_claim(claim, top_k=top_k)
