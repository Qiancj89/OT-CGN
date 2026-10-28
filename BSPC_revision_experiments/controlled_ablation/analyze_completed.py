"""Audit completed predictions and export the combined repeated-run statistics.

This script performs no training or model inference. Run run.py --mode evaluate
first to verify checkpoint provenance and refresh the paired statistics.
"""

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[2]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT


import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
REV = HERE.parent
MODEL = REV.parent
OUT = HERE / "evaluation"
SEEDS = (11, 29, 47)
VARIANTS = ("Full", "No_Transport", "No_BM_Input")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_zero(value):
    return 0.0 if abs(value) < 1e-12 else value


def main():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    inputs = {
        "train_csv_sha256": sha256(DATA_ROOT / 'advanced_clinical_data.csv'),
        "test_csv_sha256": sha256(DATA_ROOT / 'advanced_test_clinical_data.csv'),
        "model_code_sha256": sha256(MODEL / "exp_ablation/ablation_models.py"),
        "evaluator_sha256": sha256(REV / "evaluate_multiseed.py"),
    }
    checked = []
    reference = None
    for variant in VARIANTS:
        for seed in SEEDS:
            name = f"{variant}_seed{seed}"
            folder = OUT / name
            result = json.loads((folder / "completed.json").read_text(encoding="utf-8"))
            manifest = result["manifest"]
            for key, digest in inputs.items():
                assert manifest[key] == digest, (name, key)
            checkpoint = REV / "multiseed_results" / name / "best_combined_model.pth"
            assert manifest["checkpoint_sha256"] == sha256(checkpoint), name
            assert manifest["last_logged_epoch"] == 200, name
            assert result["parameters"] == 68095578, name

            images = pd.read_csv(folder / "image_predictions.csv")
            records = pd.read_csv(folder / "record_predictions.csv").set_index("Record")
            assert len(images) == 266 and len(records) == 67, name
            assert records.index.is_unique and records.GT.value_counts().to_dict() == {0: 56, 1: 11}
            assert np.isfinite(images.select_dtypes("number").to_numpy()).all(), name
            assert np.isfinite(records.select_dtypes("number").to_numpy()).all(), name
            if reference is None:
                reference = records.GT
            pd.testing.assert_series_equal(records.GT, reference)
            grouped = images.groupby("Record", sort=True).agg(
                GT=("GT", "first"), Prob=("Prob", "mean"), DSC=("DSC", "mean")
            )
            pd.testing.assert_frame_equal(records, grouped, atol=1e-12, rtol=1e-12)

            y, probability = records.GT.to_numpy(), records.Prob.to_numpy()
            decision = probability > 0.5
            tp = np.sum(decision & (y == 1))
            tn = np.sum(~decision & (y == 0))
            fp = np.sum(decision & (y == 0))
            fn = np.sum(~decision & (y == 1))
            pos, neg = probability[y == 1], probability[y == 0]
            auc = np.mean((pos[:, None] > neg) + 0.5 * (pos[:, None] == neg))
            recomputed = {
                "AUC": auc, "Accuracy": (tp + tn) / 67,
                "Recall": tp / (tp + fn), "Specificity": tn / (tn + fp),
                "F1-Score": 2 * tp / (2 * tp + fp + fn),
                "DSC": images.DSC.mean(), "RecordMeanDSC": records.DSC.mean(),
            }
            for key, value in recomputed.items():
                assert np.isclose(result["metrics"][key], value, atol=1e-12), (name, key)
            if variant == "Full":
                previous = pd.read_csv(REV / "multiseed_evaluation" / name / "record_predictions.csv").set_index("Record")
                pd.testing.assert_frame_equal(records, previous, atol=1e-12, rtol=1e-12)
            checked.append({"Model": name, "Epochs": 200, "Records": 67, "Images": 266,
                            "Parameters": result["parameters"], "CheckpointSHA256": manifest["checkpoint_sha256"]})

    old = pd.read_csv(REV / "multiseed_evaluation/per_seed_metrics.csv")
    new = pd.read_csv(OUT / "per_seed_metrics.csv")
    combined = pd.concat([old, new.loc[new.Variant != "Full"]], ignore_index=True)
    assert len(combined) == 21 and not combined.duplicated(["Variant", "Seed"]).any()
    assert (combined.LastLoggedEpoch == 200).all()
    combined.to_csv(OUT / "combined_per_seed_metrics.csv", index=False, encoding="utf-8-sig")
    old_summary = json.loads((REV / "multiseed_evaluation/summary.json").read_text(encoding="utf-8"))["summary"]
    for key, value in old_summary["Full"].items():
        assert np.isclose(value["mean"], summary["summary"]["Full"][key]["mean"])
        assert np.isclose(value["sd"], summary["summary"]["Full"][key]["sd"])
    combined_summary = {**old_summary, **{v: summary["summary"][v] for v in VARIANTS[1:]}}
    for variant, values in combined_summary.items():
        for key, result in values.items():
            data = combined.loc[combined.Variant == variant, key]
            assert np.isclose(data.mean(), result["mean"]), (variant, key, "mean")
            assert np.isclose(data.std(ddof=1), result["sd"]), (variant, key, "sd")
    (OUT / "combined_summary.json").write_text(json.dumps({
        "summary": combined_summary,
        "original_paired_family": "multiseed_evaluation/summary.json: four legacy contrasts",
        "matched_paired_family": "controlled_ablation/evaluation/summary.json: two additional contrasts",
        "notes": "Full reference fits are reused, giving 21 unique fits, not 24."
    }, indent=2), encoding="utf-8")

    def pm(variant, metric):
        result = summary["summary"][variant][metric]
        return f'{result["mean"]:.4f} +/- {result["sd"]:.4f}'

    lines = ["# Completed matched ablation analysis", "",
             "All six added fits reached epoch 200. The three existing Full fits are reused.",
             "Nine frozen checkpoint evaluations were verified against checkpoint, code, and input SHA256 manifests.",
             "Each evaluation contains the same 67 test records (56 negative, 11 positive) and 266 images.", "",
             "## Means and sample standard deviations", "",
             "| Model | AUC | AP | Sensitivity | Specificity | F1 | Image DSC |",
             "|---|---|---|---|---|---|---|"]
    for variant in VARIANTS:
        lines.append("| " + " | ".join([variant, *[pm(variant, key) for key in
                     ("AUC", "AP", "Recall", "Specificity", "F1-Score", "DSC")]]) + " |")
    lines += ["", "## Paired contrasts", "",
              "Differences use Full minus comparator and the mean difference across seeds, not ensemble AUC.",
              "Both contrasts use 5,000 paired outcome-stratified record bootstraps and 5,000 joint-seed record-wise swaps.",
              "Holm correction covers the two additional AUC contrasts, separately from the four legacy contrasts.", "",
              "| Comparator | AUC difference | 95% CI | Raw p | Holm p | Record DSC difference | 95% CI |",
              "|---|---|---|---|---|---|---|"]
    for row in summary["paired"]:
        lines.append(
            f'| {row["Comparison"].removeprefix("Full - ")} | {row["AUC_difference"]:+.4f} | '
            f'[{clean_zero(row["AUC_CI_low"]):.4f}, {clean_zero(row["AUC_CI_high"]):.4f}] | '
            f'{row["AUC_permutation_p"]:.4f} | {row["AUC_Holm_p"]:.4f} | '
            f'{row["RecordMeanDSC_difference"]:+.4f} | '
            f'[{clean_zero(row["DSC_CI_low"]):.4f}, {clean_zero(row["DSC_CI_high"]):.4f}] |'
        )
    lines += ["", "## Interpretation", "",
              "No_Transport has higher mean AUC, AP, specificity, and F1 than Full, while Full has higher mean sensitivity.",
              "No_BM_Input has higher mean AUC and specificity, while Full has higher mean AP and sensitivity.",
              "The two adjusted AUC p values exceed 0.05. This is not an equivalence test.",
              "The No_Transport AUC interval upper endpoint is numerically near zero (-3.7e-17) and is reported as 0.0000.",
              "It is not interpreted as evidence that a bootstrap interval excludes zero.",
              "Both record-mean DSC intervals include zero. Image-mean DSC and record-mean DSC are distinct estimands.",
              "The original primary model is retained. No checkpoint or seed was selected using these test comparisons.",
              "Intervals condition on the fitted seeds and record-level independence and do not establish patient-clustered or training-seed population uncertainty.", ""]
    (OUT / "completed_controls_report.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "verification.json").write_text(json.dumps({
        "models": checked, "combined_unique_fits": 21,
        "full_reference_predictions_unchanged": True,
        "finite_predictions": True, "record_labels_and_order_match": True,
        "per_record_aggregation_verified": True, "metrics_independently_recomputed": list(recomputed),
        "input_and_code_sha256": inputs,
        "zero_endpoint_reporting_tolerance": 1e-12,
    }, indent=2), encoding="utf-8")
    print("Verified 9 checkpoint evaluations and exported 21 unique repeated fits.")
    print(OUT / "completed_controls_report.md")


if __name__ == "__main__":
    main()
