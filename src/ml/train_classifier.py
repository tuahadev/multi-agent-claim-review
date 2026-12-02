"""Phase 1, step 3: train the fraud classifier.

- Logistic regression (baseline) and XGBoost, both with class weighting for imbalance.
- Hyperparameters chosen by 5-fold CV on the TRAIN split only.
- Decision threshold and the Fraud Agent's "uncertain band" tuned on the VAL split.
- The TEST split is not read here at all.

Outputs (models/):
    fraud_model.joblib    the selected sklearn Pipeline (preprocessing + model)
    fraud_config.json     threshold, uncertain band, feature lists, val metrics
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
SEED = 42

LABEL = "fraud_reported"
# Never given to the model: identifiers, raw dates (replaced by engineered day counts),
# the synthetic filed-date fields (random noise by construction), and the label itself.
EXCLUDE = [
    "claim_id", LABEL, "policy_bind_date", "incident_date", "filed_date",
    "days_incident_to_filed",
]
# High-cardinality fields with few claims per value: the model memorises noise from them
# (e.g. "auto_model = X6 raises fraud risk"), which hurts explanation quality. Dropping
# them gave equal-or-better 5-fold CV PR-AUC on train (LR 0.625 -> 0.645). They remain
# in the claim record, so agents can still see and reason about them.
NOISY_FEATURES = [
    "auto_model", "auto_make", "incident_city", "insured_occupation",
    "incident_state", "policy_state",
]
EXCLUDE += NOISY_FEATURES


def load_split(name: str):
    df = pd.read_csv(DATA / f"{name}.csv", keep_default_na=False)
    X = df.drop(columns=EXCLUDE)
    y = (df[LABEL] == "Y").astype(int)
    return X, y


def feature_lists(X: pd.DataFrame):
    categorical = X.select_dtypes(include=["object", "string"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    return categorical, numeric


def preprocessor(categorical, numeric, scale: bool) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ("num", num, numeric),
    ])


def best_threshold(y, scores) -> float:
    """Threshold on val that maximises F1 (search over the observed scores)."""
    candidates = np.unique(np.round(scores, 3))
    f1s = [f1_score(y, scores >= t, zero_division=0) for t in candidates]
    return round(float(candidates[int(np.argmax(f1s))]), 3)


def uncertain_band(y, scores, threshold, min_recall=0.95, min_precision=0.90):
    """Score range where the Fraud Agent must gather extra evidence, read off val.

    low  = largest cutoff that still keeps >= 95% of fraud cases at or above it
           (so at most ~5% of fraud is ever waved through on the score alone)
    high = smallest cutoff above which >= 90% of claims are fraud (min 10 claims)
    Falls back toward the threshold if the val data can't support a bound.
    """
    y, scores = np.asarray(y), np.asarray(scores)
    grid = np.round(np.arange(0.01, 0.99, 0.01), 2)
    low_ok = [t for t in grid if t <= threshold and (scores[y == 1] >= t).mean() >= min_recall]
    high_ok = [t for t in grid if t >= threshold and (scores >= t).sum() >= 10
               and y[scores >= t].mean() >= min_precision]
    low = max(low_ok) if low_ok else round(threshold / 2, 2)
    high = min(high_ok) if high_ok else round((1 + threshold) / 2, 2)
    return float(low), float(high)


def metrics(y, scores, threshold) -> dict:
    pred = scores >= threshold
    return {
        "precision": round(precision_score(y, pred, zero_division=0), 3),
        "recall": round(recall_score(y, pred), 3),
        "f1": round(f1_score(y, pred), 3),
        "pr_auc": round(average_precision_score(y, scores), 3),
    }


def main() -> None:
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    categorical, numeric = feature_lists(X_train)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    candidates = {
        "logistic_regression": GridSearchCV(
            Pipeline([
                ("prep", preprocessor(categorical, numeric, scale=True)),
                ("model", LogisticRegression(class_weight="balanced", max_iter=5000)),
            ]),
            {"model__C": [0.01, 0.1, 1.0]},
            scoring="average_precision", cv=cv,
        ),
        "xgboost": GridSearchCV(
            Pipeline([
                ("prep", preprocessor(categorical, numeric, scale=False)),
                ("model", XGBClassifier(
                    scale_pos_weight=pos_weight, eval_metric="logloss",
                    random_state=SEED, n_jobs=-1,
                )),
            ]),
            {
                "model__max_depth": [2, 3, 4],
                "model__n_estimators": [100, 300],
                "model__learning_rate": [0.05, 0.1],
            },
            scoring="average_precision", cv=cv,
        ),
    }

    results = {}
    for name, search in candidates.items():
        search.fit(X_train, y_train)
        scores = search.predict_proba(X_val)[:, 1]
        thr = best_threshold(y_val, scores)
        results[name] = {
            "estimator": search.best_estimator_,
            "params": search.best_params_,
            "threshold": thr,
            "val_scores": scores,
            "val": metrics(y_val, scores, thr),
        }
        print(f"{name:20s} val {results[name]['val']}  threshold={thr}  params={search.best_params_}")

    chosen = max(results, key=lambda n: results[n]["val"]["pr_auc"])
    best = results[chosen]
    low, high = uncertain_band(y_val, best["val_scores"], best["threshold"])
    print(f"\nselected: {chosen}  (higher val PR-AUC)")
    print(f"uncertain band: {low} - {high}")
    in_band = ((best["val_scores"] >= low) & (best["val_scores"] <= high)).mean()
    print(f"share of val claims in uncertain band: {in_band:.0%}")

    MODELS.mkdir(exist_ok=True)
    joblib.dump(best["estimator"], MODELS / "fraud_model.joblib")
    config = {
        "model": chosen,
        "params": {k: (v.item() if hasattr(v, "item") else v) for k, v in best["params"].items()},
        "threshold": best["threshold"],
        "uncertain_band": {"low": low, "high": high},
        "categorical_features": categorical,
        "numeric_features": numeric,
        "excluded_columns": EXCLUDE,
        "val_metrics": {n: r["val"] for n, r in results.items()},
    }
    (MODELS / "fraud_config.json").write_text(json.dumps(config, indent=2))
    print(f"saved model + config to {MODELS}")


if __name__ == "__main__":
    main()
