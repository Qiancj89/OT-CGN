"""Biomarker-only baselines requested during BSPC peer review.

The models are fitted on advanced_clinical_data.csv and evaluated once on the
untouched advanced_test_clinical_data.csv. The script writes point estimates
and patient-level bootstrap confidence intervals.
"""

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[1]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT


from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent
TRAIN_CSV = DATA_ROOT / 'advanced_clinical_data.csv'
TEST_CSV = DATA_ROOT / 'advanced_test_clinical_data.csv'
SEED = 20260905
N_BOOT = 5000

FEATURE_SETS = {
    "CA125_HE4": ["CA125", "HE4"],
    "Seven_serum_markers": ["HE4", "AFP", "CEA", "CA125", "CA153", "CA199", "CA724"],
    "Biomarkers_plus_clinical": [
        "HE4", "AFP", "CEA", "CA125", "CA153", "CA199", "CA724",
        "age", "menopausal", "max_diam",
    ],
}


def metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    return {
        "AUC": roc_auc_score(y, prob),
        "AP": average_precision_score(y, prob),
        "Sensitivity": recall_score(y, pred, zero_division=0),
        "Specificity": tn / (tn + fp) if tn + fp else np.nan,
        "Precision": precision_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "Accuracy": accuracy_score(y, pred),
        "Brier": brier_score_loss(y, prob),
    }


def bootstrap(y, prob):
    rng = np.random.default_rng(SEED)
    point = metrics(y, prob)
    draws = {key: [] for key in point}
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        sample = metrics(y[idx], prob[idx])
        for key, value in sample.items():
            if np.isfinite(value):
                draws[key].append(value)
    return {
        key: {
            "estimate": float(value),
            "ci_low": float(np.percentile(draws[key], 2.5)),
            "ci_high": float(np.percentile(draws[key], 97.5)),
        }
        for key, value in point.items()
    }


def main():
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    y_train = train["Malignant"].astype(int).to_numpy()
    y_test = test["Malignant"].astype(int).to_numpy()
    all_results = {}
    prediction_table = pd.DataFrame({"Patient": test["English_Name"], "Malignant": y_test})

    for name, columns in FEATURE_SETS.items():
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED)),
        ])
        pipeline.fit(train[columns], y_train)
        prob = pipeline.predict_proba(test[columns])[:, 1]
        all_results[name] = bootstrap(y_test, prob)
        prediction_table[f"{name}_prob"] = prob

        observed, predicted = calibration_curve(y_test, prob, n_bins=5, strategy="quantile")
        all_results[name]["calibration_curve"] = {
            "mean_predicted_probability": predicted.tolist(),
            "observed_fraction_positive": observed.tolist(),
        }

    prediction_table.to_csv(OUT_DIR / "biomarker_baseline_predictions.csv", index=False)
    (OUT_DIR / "biomarker_baseline_results.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8"
    )

    rows = []
    for model, result in all_results.items():
        row = {"Model": model}
        for metric, values in result.items():
            if metric == "calibration_curve":
                continue
            row[metric] = values["estimate"]
            row[f"{metric}_CI_low"] = values["ci_low"]
            row[f"{metric}_CI_high"] = values["ci_high"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT_DIR / "biomarker_baseline_summary.csv", index=False)
    print(pd.DataFrame(rows)[["Model", "AUC", "Sensitivity", "Specificity", "F1", "Brier"]].to_string(index=False))


if __name__ == "__main__":
    main()
