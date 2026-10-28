"""Analyze completed crossover reader-study ratings."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[2]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT


import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import accuracy_score, cohen_kappa_score, roc_auc_score


DIAGNOSTIC_SHEET = "诊断盲评"
EXPLANATION_SHEET = "概念与解释评价"
CONCEPT_COLUMNS = [
    "Internal_Echo_1_4",
    "Morphology_0_1",
    "Boundary_0_1",
    "Solid_0_1",
    "Septation_0_1",
    "Papillary_Projection_0_1",
    "Blood_Flow_0_1",
]
KEY_COLUMNS = [
    "Internal_Echo_1_4",
    "Morphology",
    "Boundary",
    "Solid",
    "Separation",
    "Nipple",
    "Blood_Flow",
]


def load_ratings(path: Path):
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path, sheet_name=DIAGNOSTIC_SHEET), pd.read_excel(path, sheet_name=EXPLANATION_SHEET)
    raise ValueError("Use the supplied .xlsx workbook so sheet and column names remain fixed")


def validate(diagnostic, explanation):
    required = {
        "Reader_ID",
        "Session",
        "Case_ID",
        "Mode",
        "Malignancy_Probability_0_100",
        "Binary_Diagnosis_0_1",
        "Confidence_1_5",
    }
    missing = required - set(diagnostic.columns)
    if missing:
        raise ValueError(f"Missing diagnostic columns: {sorted(missing)}")
    diagnostic = diagnostic.dropna(subset=["Reader_ID", "Case_ID", "Mode"]).copy()
    duplicated = diagnostic.duplicated(["Reader_ID", "Case_ID", "Mode"], keep=False)
    if duplicated.any():
        raise ValueError("Each reader/case/mode combination must occur exactly once")
    if not diagnostic.Malignancy_Probability_0_100.dropna().between(0, 100).all():
        raise ValueError("Malignancy probability must be between 0 and 100")
    return diagnostic, explanation.dropna(subset=["Reader_ID", "Case_ID"]).copy()


def reader_metrics(frame):
    rows = []
    for (reader, mode), part in frame.groupby(["Reader_ID", "Mode"]):
        y, p = part.Malignant.astype(int), part.Malignancy_Probability_0_100.astype(float) / 100
        pred = part.Binary_Diagnosis_0_1.astype(int)
        duration = pd.to_numeric(part.get("Duration_Minutes"), errors="coerce")
        rows.append(
            {
                "Reader_ID": reader,
                "Mode": mode,
                "N": len(part),
                "AUC": roc_auc_score(y, p),
                "Accuracy": accuracy_score(y, pred),
                "Sensitivity": ((pred == 1) & (y == 1)).sum() / max(1, (y == 1).sum()),
                "Specificity": ((pred == 0) & (y == 0)).sum() / max(1, (y == 0).sum()),
                "Brier": np.mean((p - y) ** 2),
                "MeanConfidence": part.Confidence_1_5.astype(float).mean(),
                "MedianDurationMinutes": duration.median(),
            }
        )
    return pd.DataFrame(rows)


def paired_tests(frame, bootstrap=5000, seed=20260916):
    rng = np.random.default_rng(seed)
    rows = []
    for reader, part in frame.groupby("Reader_ID"):
        aided = part[part.Mode == "Aided"].set_index("Case_ID")
        unaided = part[part.Mode == "Unaided"].set_index("Case_ID")
        common = aided.index.intersection(unaided.index)
        aided, unaided = aided.loc[common], unaided.loc[common]
        if not np.array_equal(aided.Malignant.astype(int), unaided.Malignant.astype(int)):
            raise ValueError(f"Ground-truth mismatch for {reader}")
        y = aided.Malignant.to_numpy(dtype=int)
        pa = aided.Malignancy_Probability_0_100.to_numpy(dtype=float) / 100
        pu = unaided.Malignancy_Probability_0_100.to_numpy(dtype=float) / 100
        auc_difference = roc_auc_score(y, pa) - roc_auc_score(y, pu)
        positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        samples = []
        for _ in range(bootstrap):
            indices = np.r_[rng.choice(positive, len(positive)), rng.choice(negative, len(negative))]
            samples.append(roc_auc_score(y[indices], pa[indices]) - roc_auc_score(y[indices], pu[indices]))
        ya = aided.Binary_Diagnosis_0_1.to_numpy(dtype=int)
        yu = unaided.Binary_Diagnosis_0_1.to_numpy(dtype=int)
        correct_a, correct_u = ya == y, yu == y
        gained = int((correct_a & ~correct_u).sum())
        lost = int((~correct_a & correct_u).sum())
        mcnemar_p = binomtest(min(gained, lost), gained + lost, 0.5).pvalue if gained + lost else 1.0
        confidence_test = wilcoxon(
            aided.Confidence_1_5.astype(float), unaided.Confidence_1_5.astype(float), zero_method="zsplit"
        )
        aided_duration = pd.to_numeric(aided.get("Duration_Minutes"), errors="coerce")
        unaided_duration = pd.to_numeric(unaided.get("Duration_Minutes"), errors="coerce")
        duration_pairs = pd.concat([aided_duration, unaided_duration], axis=1).dropna()
        duration_test_p = np.nan
        median_duration_difference = np.nan
        if len(duration_pairs):
            duration_test_p = wilcoxon(
                duration_pairs.iloc[:, 0], duration_pairs.iloc[:, 1], zero_method="zsplit"
            ).pvalue
            median_duration_difference = float(
                (duration_pairs.iloc[:, 0] - duration_pairs.iloc[:, 1]).median()
            )
        rows.append(
            {
                "Reader_ID": reader,
                "NPaired": len(common),
                "AUC_Difference_AidedMinusUnaided": auc_difference,
                "AUC_CI_Low": np.quantile(samples, 0.025),
                "AUC_CI_High": np.quantile(samples, 0.975),
                "AccuracyGainedCases": gained,
                "AccuracyLostCases": lost,
                "McNemarExactP": mcnemar_p,
                "ConfidenceWilcoxonP": confidence_test.pvalue,
                "MedianDurationDifferenceMinutes": median_duration_difference,
                "DurationWilcoxonP": duration_test_p,
            }
        )
    return pd.DataFrame(rows)


def explanation_summary(explanation, key):
    reference = key[["Case_ID"] + KEY_COLUMNS].copy()
    reference.columns = ["Case_ID"] + [f"Reference_{column}" for column in KEY_COLUMNS]
    merged = explanation.merge(reference, on="Case_ID", how="inner")
    agreement = []
    for reader, part in merged.groupby("Reader_ID"):
        for reader_col, key_col in zip(CONCEPT_COLUMNS, KEY_COLUMNS):
            reference_col = f"Reference_{key_col}"
            available = part[[reader_col, reference_col]].dropna()
            weights = "quadratic" if reader_col == "Internal_Echo_1_4" else None
            agreement.append(
                {
                    "Reader_ID": reader,
                    "Concept": reader_col,
                    "N": len(available),
                    "Accuracy": accuracy_score(available[reference_col], available[reader_col]),
                    "Kappa": cohen_kappa_score(available[reference_col], available[reader_col], weights=weights),
                }
            )
    likert_columns = [
        "Segmentation_Quality_1_5",
        "Concept_Consistency_1_5",
        "Explanation_Usefulness_1_5",
    ]
    likert = []
    for column in likert_columns:
        values = pd.to_numeric(explanation[column], errors="coerce").dropna()
        likert.append(
            {
                "Measure": column,
                "N": len(values),
                "Median": values.median(),
                "Q1": values.quantile(0.25),
                "Q3": values.quantile(0.75),
                "ProportionAtLeast4": (values >= 4).mean(),
            }
        )
    pairwise = []
    for reader_a, reader_b in combinations(sorted(explanation.Reader_ID.unique()), 2):
        a = explanation[explanation.Reader_ID == reader_a].set_index("Case_ID")
        b = explanation[explanation.Reader_ID == reader_b].set_index("Case_ID")
        common = a.index.intersection(b.index)
        for column in likert_columns:
            values = pd.concat([a.loc[common, column], b.loc[common, column]], axis=1).dropna()
            pairwise.append(
                {
                    "ReaderA": reader_a,
                    "ReaderB": reader_b,
                    "Measure": column,
                    "N": len(values),
                    "WeightedKappa": cohen_kappa_score(values.iloc[:, 0], values.iloc[:, 1], weights="quadratic")
                    if len(values)
                    else np.nan,
                }
            )
    return pd.DataFrame(agreement), pd.DataFrame(likert), pd.DataFrame(pairwise)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results" / "reader_study")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    diagnostic, explanation = validate(*load_ratings(args.ratings))
    start = pd.to_datetime(diagnostic.get("Start_Time"), errors="coerce")
    end = pd.to_datetime(diagnostic.get("End_Time"), errors="coerce")
    diagnostic["Duration_Minutes"] = (end - start).dt.total_seconds() / 60.0
    diagnostic.loc[diagnostic.Duration_Minutes <= 0, "Duration_Minutes"] = np.nan
    key = pd.read_csv(args.key)
    diagnostic = diagnostic.merge(key[["Case_ID", "Malignant"]], on="Case_ID", how="inner")
    metrics = reader_metrics(diagnostic)
    paired = paired_tests(diagnostic, args.bootstrap)
    agreement, likert, pairwise = explanation_summary(explanation, key)
    metrics.to_csv(args.output / "reader_metrics.csv", index=False)
    paired.to_csv(args.output / "paired_aided_vs_unaided.csv", index=False)
    agreement.to_csv(args.output / "concept_agreement_with_reference.csv", index=False)
    likert.to_csv(args.output / "explanation_likert_summary.csv", index=False)
    pairwise.to_csv(args.output / "inter_reader_agreement.csv", index=False)
    summary = {
        "ratings": str(args.ratings),
        "key": str(args.key),
        "bootstrap_replicates": args.bootstrap,
        "readers": sorted(diagnostic.Reader_ID.unique().tolist()),
        "cases": int(diagnostic.Case_ID.nunique()),
        "warning": "Exploratory reader study; report confidence intervals and avoid superiority claims if underpowered.",
    }
    (args.output / "analysis_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Completed. Results: {args.output}")


if __name__ == "__main__":
    main()
