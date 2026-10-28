"""Audit the three returned Chinese reader forms without altering their contents."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[2]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT


import json
import hashlib
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "reader_study_completed"
FILES = [ROOT / f"医生盲评记录表 - 中文{reader}.xlsx" for reader in "ABC"]
KEY = ROOT / "reader_packets" / "COORDINATOR_ONLY" / "case_key_with_ground_truth.csv"
SCHEDULE = ROOT / "reader_packets" / "COORDINATOR_ONLY" / "reader_schedule.csv"
REPS = 5000


def roc_auc_score(y: np.ndarray, p: np.ndarray) -> float:
    positive, negative = p[y == 1], p[y == 0]
    if not len(positive) or not len(negative):
        raise ValueError("AUC requires both pathology classes")
    comparisons = positive[:, None] - negative[None, :]
    return float(((comparisons > 0).sum() + .5 * (comparisons == 0).sum()) / comparisons.size)


def exact_mcnemar_p(gained: int, lost: int) -> float:
    n = gained + lost
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gained, lost) + 1)) / 2**n)


def diagnostic_rows(path: Path, reader: str) -> pd.DataFrame:
    source = pd.read_excel(path, sheet_name="诊断盲评")
    assert source.columns[0] == "Reader_ID" and source.columns[2] == "Sequence"
    rows = source.loc[source.iloc[:, 3].notna()].iloc[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]].copy()
    rows.columns = ["Reader_ID", "Session", "Sequence", "Number", "RecordedMode",
                    "StartTime", "EndTime", "Probability", "Diagnosis", "ORADS",
                    "ManagementAdvice", "Confidence"]
    assert len(rows) == 134 and rows.Reader_ID.eq(f"Reader_{reader}").all()
    assert rows.Number.eq(rows.Sequence).all(), "Case numbers must be session sequence numbers"
    assert not rows.duplicated(["Reader_ID", "Session", "Sequence"]).any()
    assert rows[["Probability", "Diagnosis", "RecordedMode"]].notna().all().all()
    assert rows.Probability.between(0, 100).all()
    assert rows.Diagnosis.isin([0, 1]).all()
    assert rows.RecordedMode.isin([0, 1]).all()
    return rows


def explanation_rows(path: Path, reader: str) -> pd.DataFrame:
    source = pd.read_excel(path, sheet_name="概念与解释评价")
    rows = source.loc[source.iloc[:, 2].notna()].iloc[:, [0, 1, 2, 10, 11, 12, 13]].copy()
    rows.columns = ["Reader_ID", "Session", "Sequence", "SegQuality", "ConceptConsistency",
                    "ExplanationUsefulness", "Misleading"]
    assert rows.Reader_ID.eq(f"Reader_{reader}").all()
    return rows


def binary_metrics(part: pd.DataFrame) -> dict:
    y = part.Malignant.to_numpy(dtype=int)
    p = part.Probability.to_numpy(dtype=float) / 100
    pred = part.Diagnosis.to_numpy(dtype=int)
    return {
        "N": len(part), "Positive": int(y.sum()),
        "AUC": float(roc_auc_score(y, p)),
        "Accuracy": float(np.mean(pred == y)),
        "Sensitivity": float(np.mean(pred[y == 1] == 1)),
        "Specificity": float(np.mean(pred[y == 0] == 0)),
        "Brier": float(np.mean((p - y) ** 2)),
        "ConfidenceN": int(part.Confidence.notna().sum()),
        "MeanConfidence": float(part.Confidence.mean()),
    }


def paired_result(part: pd.DataFrame, seed: int) -> tuple[list[dict], dict]:
    reader = part.Reader_ID.iloc[0]
    counts = part.groupby("Case_ID").Mode.nunique()
    cases = counts[counts == 2].index
    selected = part.loc[part.Case_ID.isin(cases)].copy()
    assert len(selected) == 2 * len(cases)
    aided = selected.loc[selected.Mode.eq("Aided")].set_index("Case_ID").loc[cases]
    unaided = selected.loc[selected.Mode.eq("Unaided")].set_index("Case_ID").loc[cases]
    assert aided.Malignant.equals(unaided.Malignant)
    y = aided.Malignant.to_numpy(dtype=int)
    pa = aided.Probability.to_numpy(dtype=float) / 100
    pu = unaided.Probability.to_numpy(dtype=float) / 100
    rng = np.random.default_rng(seed)
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    diffs = np.empty(REPS)
    for index in range(REPS):
        draw = np.r_[rng.choice(positive, len(positive), replace=True),
                     rng.choice(negative, len(negative), replace=True)]
        diffs[index] = roc_auc_score(y[draw], pa[draw]) - roc_auc_score(y[draw], pu[draw])
    correct_a = aided.Diagnosis.to_numpy(dtype=int) == y
    correct_u = unaided.Diagnosis.to_numpy(dtype=int) == y
    gained = int(np.count_nonzero(correct_a & ~correct_u))
    lost = int(np.count_nonzero(~correct_a & correct_u))
    p_mcnemar = exact_mcnemar_p(gained, lost)
    confidence_pairs = aided.Confidence.notna() & unaided.Confidence.notna()
    paired = {
        "Reader_ID": reader, "PairedCases": len(cases), "PositivePairs": int(y.sum()),
        "AUC_Difference": float(roc_auc_score(y, pa) - roc_auc_score(y, pu)),
        "AUC_CI_Low": float(np.quantile(diffs, 0.025)),
        "AUC_CI_High": float(np.quantile(diffs, 0.975)),
        "AccuracyGained": gained, "AccuracyLost": lost, "McNemarExactP": p_mcnemar,
        "ConfidencePairedN": int(confidence_pairs.sum()),
        "MeanConfidenceDifference": float((aided.Confidence - unaided.Confidence).loc[confidence_pairs].mean()),
    }
    metrics = []
    for mode, frame in (("Aided", aided), ("Unaided", unaided)):
        metrics.append({"Reader_ID": reader, "Mode": mode, **binary_metrics(frame)})
    return metrics, paired


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Data Validation extension is not supported")
        ratings = pd.concat([diagnostic_rows(path, reader) for path, reader in zip(FILES, "ABC")],
                            ignore_index=True)
        explanations = pd.concat([explanation_rows(path, reader) for path, reader in zip(FILES, "ABC")],
                                 ignore_index=True)
    schedule = pd.read_csv(SCHEDULE)
    key = pd.read_csv(KEY, usecols=["Case_ID", "Malignant"])
    assert len(schedule) == len(ratings) == 402 and len(key) == 67
    scheduled = schedule.rename(columns={"Mode": "Mode_scheduled"})
    merged = ratings.merge(scheduled, on=["Reader_ID", "Session", "Sequence"],
                           how="left", validate="one_to_one")
    assert merged.Case_ID.notna().all()
    merged["Mode"] = merged.RecordedMode.map({1: "Aided", 0: "Unaided"})
    merged["ModeConcordant"] = merged.Mode.eq(merged.Mode_scheduled)
    mismatches = merged.loc[~merged.ModeConcordant,
                            ["Reader_ID", "Session", "Sequence", "Case_ID", "Mode", "Mode_scheduled"]]
    accepted = merged.loc[merged.ModeConcordant].merge(key, on="Case_ID", how="left", validate="many_to_one")
    assert accepted.Malignant.notna().all() and int(key.Malignant.sum()) == 11
    metrics, paired = [], []
    for reader, part in accepted.groupby("Reader_ID"):
        rows, result = paired_result(part, 20261021 + ord(reader[-1]))
        metrics.extend(rows)
        paired.append(result)
    metric_frame = pd.DataFrame(metrics)
    paired_frame = pd.DataFrame(paired)
    likert_rows = []
    for reader, part in explanations.groupby("Reader_ID"):
        for column in ("SegQuality", "ConceptConsistency", "ExplanationUsefulness"):
            values = pd.to_numeric(part[column], errors="coerce").dropna()
            assert values.between(1, 5).all()
            likert_rows.append({"Reader_ID": reader, "Measure": column, "N": len(values),
                                "Median": float(values.median()) if len(values) else None,
                                "Q1": float(values.quantile(.25)) if len(values) else None,
                                "Q3": float(values.quantile(.75)) if len(values) else None,
                                "AtLeast4": int((values >= 4).sum())})
        misleading = pd.to_numeric(part.Misleading, errors="coerce").dropna()
        assert misleading.isin([0, 1]).all()
        likert_rows.append({"Reader_ID": reader, "Measure": "Misleading", "N": len(misleading),
                            "Median": None, "Q1": None, "Q3": None,
                            "AtLeast4": None, "Yes": int(misleading.sum())})
    likert = pd.DataFrame(likert_rows)
    aid_protocol = json.loads((ROOT / "reader_aid" / "protocol.json").read_text(encoding="utf-8"))
    current_checkpoint = Path(aid_protocol["checkpoint"])
    digest = hashlib.sha256()
    with current_checkpoint.open("rb") as checkpoint_file:
        for block in iter(lambda: checkpoint_file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    current_hash = digest.hexdigest()
    explanation_linkage = {}
    for reader, part in explanations.groupby("Reader_ID"):
        if part.Session.notna().all():
            joined = part.merge(schedule, on=["Reader_ID", "Session", "Sequence"], how="left")
            explanation_linkage[reader] = {"rows": len(part), "aided_schedule": int(joined.Mode.eq("Aided").sum()),
                                           "unique_cases": int(joined.Case_ID.nunique())}
        else:
            explanation_linkage[reader] = {"rows": len(part), "session_missing": int(part.Session.isna().sum()),
                                           "case_linkable": False}
    metric_frame.to_csv(OUT / "paired_condition_metrics.csv", index=False)
    paired_frame.to_csv(OUT / "paired_differences.csv", index=False)
    likert.to_csv(OUT / "explanation_availability.csv", index=False)
    mismatches.to_csv(OUT / "mode_mismatches.csv", index=False)
    summary = {
        "source_workbooks": [path.name for path in FILES],
        "scheduled_and_filled_diagnoses": len(ratings),
        "mode_concordant_diagnoses": len(accepted),
        "discordant_mode_rows": len(mismatches),
        "paired_diagnoses": int(2 * paired_frame.PairedCases.sum()),
        "paired_cases_by_reader": dict(zip(paired_frame.Reader_ID, paired_frame.PairedCases)),
        "source_case_count": len(key), "source_positive_count": int(key.Malignant.sum()),
        "diagnostic_confidence_missing": int(ratings.Confidence.isna().sum()),
        "management_advice_filled_by_reader": ratings.groupby("Reader_ID").ManagementAdvice.count().to_dict(),
        "start_time_filled_by_reader": ratings.groupby("Reader_ID").StartTime.count().to_dict(),
        "end_time_filled_by_reader": ratings.groupby("Reader_ID").EndTime.count().to_dict(),
        "reader_credentials_documented": 1,
        "displayed_aid_checkpoint_sha256": aid_protocol["checkpoint_sha256"],
        "current_checkpoint_sha256": current_hash,
        "displayed_aid_matches_current_checkpoint": aid_protocol["checkpoint_sha256"] == current_hash,
        "explanation_linkage": explanation_linkage,
        "methods": "Per-reader same-case paired comparison; outcome-stratified record bootstrap "
                   "for AUC differences (5000 replicates); exact McNemar test. Missing values "
                   "are excluded per endpoint, never imputed. Three Reader_C mode conflicts and "
                   "their unmatched counterparts are excluded from paired comparisons.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(metric_frame.to_string(index=False))
    print(paired_frame.to_string(index=False))
    print(likert.to_string(index=False))


if __name__ == "__main__":
    main()
