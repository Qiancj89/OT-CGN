"""Paired analysis of the completed concept/orthogonality sensitivity runs."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[2]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT


import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


HERE = Path(__file__).resolve().parent
OUT = HERE / "completed_sensitivity_analysis"
RNG_SEED = 20260916
N_RESAMPLES = 5000

CONFIGS = {
    "d128_lambda0.05": HERE / "fast_results_seed11" / "eps0.1_iters5",
    "d64_lambda0.05": HERE / "training_results" / "d64_lambda0.05_eps0.1_iters5" / "evaluation_seed11" / "eps0.1_iters5",
    "d256_lambda0.05": HERE / "training_results" / "d256_lambda0.05_eps0.1_iters5" / "evaluation_seed11" / "eps0.1_iters5",
    "d128_lambda0.01": HERE / "training_results" / "d128_lambda0.01_eps0.1_iters5" / "evaluation_seed11" / "eps0.1_iters5",
    "d128_lambda0.1": HERE / "training_results" / "d128_lambda0.1_eps0.1_iters5" / "evaluation_seed11" / "eps0.1_iters5",
}


def stratified_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    parts = []
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        parts.append(rng.choice(idx, size=len(idx), replace=True))
    return np.concatenate(parts)


def bootstrap_delta(y, a, b, statistic, seed):
    rng = np.random.default_rng(seed)
    values = np.empty(N_RESAMPLES)
    for i in range(N_RESAMPLES):
        idx = stratified_indices(y, rng)
        values[i] = statistic(y[idx], a[idx]) - statistic(y[idx], b[idx])
    return np.quantile(values, [0.025, 0.975])


def mean_stat(_y, values):
    return float(np.mean(values))


def swap_permutation(y, a, b, statistic, observed, seed):
    rng = np.random.default_rng(seed)
    values = np.empty(N_RESAMPLES)
    for i in range(N_RESAMPLES):
        swap = rng.random(len(y)) < 0.5
        pa = np.where(swap, b, a)
        pb = np.where(swap, a, b)
        values[i] = statistic(y, pa) - statistic(y, pb)
    return (1 + np.count_nonzero(np.abs(values) >= abs(observed))) / (N_RESAMPLES + 1)


def sign_flip(values, seed):
    rng = np.random.default_rng(seed)
    observed = float(np.mean(values))
    null = np.empty(N_RESAMPLES)
    for i in range(N_RESAMPLES):
        signs = rng.choice((-1.0, 1.0), size=len(values))
        null[i] = np.mean(values * signs)
    p = (1 + np.count_nonzero(np.abs(null) >= abs(observed))) / (N_RESAMPLES + 1)
    return observed, p


def bootstrap_mean_ci(y, values, seed):
    rng = np.random.default_rng(seed)
    means = np.empty(N_RESAMPLES)
    for i in range(N_RESAMPLES):
        means[i] = np.mean(values[stratified_indices(y, rng)])
    return np.quantile(means, [0.025, 0.975])


def holm(raw):
    raw = np.asarray(raw, dtype=float)
    order = np.argsort(raw)
    adjusted = np.empty_like(raw)
    running = 0.0
    m = len(raw)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * raw[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def load_run(path):
    rec = pd.read_csv(path / "record_predictions.csv").sort_values("Record").reset_index(drop=True)
    img = pd.read_csv(path / "image_predictions.csv")
    assert len(rec) == 67 and rec["Record"].is_unique
    assert set(rec["GT"]) == {0, 1}
    return rec, img


def load_summary(path):
    summary_path = path.parent / "sensitivity_summary.csv"
    frame = pd.read_csv(summary_path)
    selected = frame.loc[(frame["Epsilon"] == 0.1) & (frame["Iterations"] == 5)]
    assert len(selected) == 1
    return selected.iloc[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {name: load_run(path) for name, path in CONFIGS.items()}
    base_rec, base_img = runs["d128_lambda0.05"]
    records = base_rec["Record"].tolist()
    y = base_rec["GT"].to_numpy(dtype=int)
    assert int(y.sum()) == 11

    metric_rows = []
    pair_rows = []
    alignment_rows = []

    for order, (name, (rec, img)) in enumerate(runs.items()):
        assert rec["Record"].tolist() == records
        assert np.array_equal(rec["GT"].to_numpy(dtype=int), y)
        prob = rec["Prob"].to_numpy(float)
        auc = roc_auc_score(y, prob)
        record_dsc = (
            img.groupby("Record", as_index=False)["DSC"].mean()
            .set_index("Record").loc[records, "DSC"].to_numpy(float)
        )
        paired = img.loc[img["TrueCEUSPair"].astype(str).str.lower().eq("true")].copy()
        assert len(paired) == 67 and paired["Record"].is_unique
        paired = paired.set_index("Record").loc[records]
        before = paired["CosineDiscrepancyBefore"].to_numpy(float)
        after = paired["CosineDiscrepancyAfter"].to_numpy(float)
        reduction = before - after
        fixed = load_summary(CONFIGS[name])
        mean_reduction, p_reduction = sign_flip(reduction, RNG_SEED + 300 + order)
        red_ci = bootstrap_mean_ci(y, reduction, RNG_SEED + 400 + order)
        alignment_rows.append({
            "Configuration": name,
            "Pairs": len(reduction),
            "BeforeMean": before.mean(),
            "AfterMean": after.mean(),
            "MeanReduction": mean_reduction,
            "RelativeReductionPercent": 100 * mean_reduction / before.mean(),
            "ReductionCI_low": red_ci[0],
            "ReductionCI_high": red_ci[1],
            "SignFlip_p": p_reduction,
            "EntropyMean": paired["NormalizedTransportEntropy"].mean(),
        })
        metric_rows.append({
            "Configuration": name,
            "Seed": 11,
            "Records": len(rec),
            "PositiveRecords": int(y.sum()),
            "AUC": auc,
            "Accuracy": float(fixed["Accuracy"]),
            "Precision": float(fixed["Precision"]),
            "Recall": float(fixed["Recall"]),
            "F1": float(fixed["F1-Score"]),
            "MacroF1": float(fixed["Macro-F1"]),
            "Kappa": float(fixed["Cohen_Kappa"]),
            "RecordMeanDSC": record_dsc.mean(),
            "ImageMeanDSC": img["DSC"].mean(),
        })
        if name == "d128_lambda0.05":
            continue
        base_prob = base_rec["Prob"].to_numpy(float)
        base_dsc = (
            base_img.groupby("Record", as_index=False)["DSC"].mean()
            .set_index("Record").loc[records, "DSC"].to_numpy(float)
        )
        auc_delta = auc - roc_auc_score(y, base_prob)
        auc_ci = bootstrap_delta(y, prob, base_prob, roc_auc_score, RNG_SEED + 10 + order)
        auc_p = swap_permutation(y, prob, base_prob, roc_auc_score, auc_delta, RNG_SEED + 20 + order)
        dsc_delta = float(np.mean(record_dsc - base_dsc))
        dsc_ci = bootstrap_delta(y, record_dsc, base_dsc, mean_stat, RNG_SEED + 30 + order)
        _, dsc_p = sign_flip(record_dsc - base_dsc, RNG_SEED + 40 + order)
        pair_rows.append({
            "Configuration": name,
            "Comparison": f"{name} - d128_lambda0.05",
            "AUC_difference": auc_delta,
            "AUC_CI_low": auc_ci[0],
            "AUC_CI_high": auc_ci[1],
            "AUC_permutation_p": auc_p,
            "RecordMeanDSC_difference": dsc_delta,
            "DSC_CI_low": dsc_ci[0],
            "DSC_CI_high": dsc_ci[1],
            "DSC_signflip_p": dsc_p,
        })

    pair_frame = pd.DataFrame(pair_rows)
    pair_frame["AUC_Holm_p"] = holm(pair_frame["AUC_permutation_p"])
    pair_frame["DSC_Holm_p"] = holm(pair_frame["DSC_signflip_p"])
    align_frame = pd.DataFrame(alignment_rows)
    align_frame["SignFlip_Holm_p"] = holm(align_frame["SignFlip_p"])
    metric_frame = pd.DataFrame(metric_rows)

    frozen = pd.read_csv(HERE / "fast_results_seed11" / "sensitivity_summary.csv")
    base_after = float(frozen.loc[(frozen["Epsilon"] == 0.1) & (frozen["Iterations"] == 5), "CosineDiscrepancyAfter"].iloc[0])
    frozen["AfterDifferenceFromTrainingSetting"] = frozen["CosineDiscrepancyAfter"] - base_after
    frozen["RelativeReductionPercent"] = 100 * (
        frozen["CosineDiscrepancyBefore"] - frozen["CosineDiscrepancyAfter"]
    ) / frozen["CosineDiscrepancyBefore"]

    metric_frame.to_csv(OUT / "configuration_metrics.csv", index=False)
    pair_frame.to_csv(OUT / "paired_vs_prespecified_baseline.csv", index=False)
    align_frame.to_csv(OUT / "feature_alignment_statistics.csv", index=False)
    frozen.to_csv(OUT / "frozen_epsilon_iteration_sensitivity.csv", index=False)

    summary = {
        "analysis_seed": RNG_SEED,
        "resamples": N_RESAMPLES,
        "scope": "Four one-factor retraining configurations, each with seed 11 only, compared with the prespecified d128/lambda0.05 seed-11 checkpoint on the same 67 test records.",
        "multiplicity": "Holm adjustment separately across four AUC comparisons, four record-mean DSC comparisons, and five within-configuration feature-discrepancy tests.",
        "alignment_interpretation": "Projected-feature cosine discrepancy is an internal feature-space consistency proxy, not landmark or anatomical registration error.",
        "metrics": metric_frame.to_dict(orient="records"),
        "paired": pair_frame.to_dict(orient="records"),
        "alignment": align_frame.to_dict(orient="records"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Completed sensitivity analysis",
        "",
        "Each retraining configuration used seed 11 only; values are not cross-seed means or standard deviations.",
        "AUC comparisons use 5,000 outcome-stratified paired bootstraps and 5,000 within-record swaps.",
        "DSC is first averaged within each record, then compared with paired bootstraps and sign flips.",
        "Holm correction is applied separately to the four AUC and four DSC comparisons.",
        "Feature-space discrepancy is not anatomical registration error.",
        "",
        "## Configuration metrics",
        "",
        "```text",
        metric_frame.to_string(index=False, float_format=lambda value: f"{value:.6f}"),
        "```",
        "",
        "## Paired comparisons against d128/lambda0.05",
        "",
        "```text",
        pair_frame.to_string(index=False, float_format=lambda value: f"{value:.6f}"),
        "```",
        "",
        "## Within-configuration feature discrepancy",
        "",
        "```text",
        align_frame.to_string(index=False, float_format=lambda value: f"{value:.6f}"),
        "```",
    ]
    (OUT / "RESULTS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(metric_frame.to_string(index=False))
    print(pair_frame.to_string(index=False))
    print(align_frame.to_string(index=False))


if __name__ == "__main__":
    main()
