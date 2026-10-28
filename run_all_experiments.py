"""Run the manuscript's existing training and test entry points in order.

The original train_kfold.py is invoked unchanged. Outputs from earlier runs are
archived on a fresh launch so corrected CSVs never reuse earlier checkpoints.
"""

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[0]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT


import argparse
import codecs
from collections import Counter
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from uuid import uuid4


MODEL_ROOT = Path(__file__).resolve().parent
ROOT = CODE_ROOT
REV = MODEL_ROOT / "BSPC_revision_experiments"
SENS = REV / "sensitivity"
STATE = MODEL_ROOT / "run_all_experiments_state.json"
LOG_ROOT = MODEL_ROOT / "run_all_experiments_logs"
ARCHIVE_ROOT = MODEL_ROOT / "run_all_experiments_archive"
TRAIN_CSV = DATA_ROOT / 'advanced_clinical_data.csv'
TEST_CSV = DATA_ROOT / 'advanced_test_clinical_data.csv'
LEGACY_BASELINES = (
    "UNet", "ResNet50", "DenseNet121", "UNetPlusPlus", "nnUNet",
    "TransUNet", "SwinUNet", "FusionTransformer", "MTL_Vanilla",
)
UNIFIED_BASELINES = (
    "B_Baseline", "CEUS_Baseline", "ABMIL", "TransMIL", "EarlyFusion",
    "LateFusion", "MTANet", "ACSNet", "NMTNet", "RMTLNet", "SAM_MTL",
)
SINGLE_ABLATIONS = ("Full", "No_BM", "No_Unpaired", "No_OT", "No_GCN")
MULTISEED_VARIANTS = ("Full", "No_OT", "No_GCN", "No_Ortho", "MLP_Control")
SEEDS = (11, 29, 47)
BIOMARKERS = (
    "age", "menopausal", "max_diam", "HE4", "AFP", "CEA", "CA125",
    "CA153", "CA199", "CA724", "NSE", "CY211",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stages():
    result = []

    def add(name, script, args=(), expected=()):
        script = MODEL_ROOT / script
        result.append({
            "name": name,
            "script": script,
            "args": tuple(map(str, args)),
            "expected": tuple(MODEL_ROOT / path for path in expected),
        })

    add("train_primary", "train_advanced.py", expected=(
        "checkpoints_advanced/best_combined_model.pth",))
    add("test_primary", "inference_advanced.py", expected=(
        "inference_results_combined/inference_patient_predictions.csv",))
    add("biomarker_baselines", "BSPC_revision_experiments/biomarker_baselines.py", expected=(
        "BSPC_revision_experiments/biomarker_baseline_summary.csv",))

    for name in LEGACY_BASELINES:
        add("train_baseline_" + name, "exp_baseline/train_baseline.py",
            ("--model", name), (f"exp_baseline/checkpoints_{name}/best_model.pth",))
    for name in UNIFIED_BASELINES:
        args = ("--model", name)
        expected = (f"exp_baseline/checkpoints_{name}/last_model.pth",
                    f"exp_baseline/checkpoints_{name}/best_auc_model.pth")
        if name == "LateFusion":
            args += ("--full-precision", "--resume")
            expected += ("exp_baseline/checkpoints_LateFusion/latest_checkpoint.pth",)
        add("train_baseline_" + name, "exp_baseline/train_unified_baseline.py",
            args, expected)
    add("test_all_architectures", "exp_evaluation/eval_clinical_comprehensive.py",
        expected=("exp_evaluation/overall_comparison_roc.pdf",))
    add("test_original_baselines", "BSPC_revision_experiments/evaluate_original_baselines.py",
        expected=("BSPC_revision_experiments/original_baseline_evaluation/summary.json",))

    for name in SINGLE_ABLATIONS:
        add("train_ablation_" + name, "exp_ablation/train_ablation.py",
            ("--model", name), (f"ablation_{name}/best_combined_model.pth",))
    add("test_single_ablations", "exp_ablation/inference_ablation.py",
        expected=("inference_ablation_results/ablation_comparison_roc.pdf",))

    for name in MULTISEED_VARIANTS:
        for seed in SEEDS:
            add(f"train_{name}_seed{seed}", "exp_ablation/train_ablation.py",
                ("--model", name, "--seed", seed, "--epochs", 200, "--save-root",
                 REV / "multiseed_results", "--resume"),
                (f"BSPC_revision_experiments/multiseed_results/{name}_seed{seed}/best_combined_model.pth",))
    add("test_multiseed", "BSPC_revision_experiments/evaluate_multiseed.py",
        expected=("BSPC_revision_experiments/multiseed_evaluation/summary.json",))
    add("verify_multiseed", "BSPC_revision_experiments/verify_multiseed_outputs.py",
        expected=("BSPC_revision_experiments/multiseed_evaluation/verification.json",))

    add("sensitivity_frozen", "BSPC_revision_experiments/sensitivity/sensitivity.py",
        ("--mode", "inference"),
        ("BSPC_revision_experiments/sensitivity/fast_results_seed11/sensitivity_summary.csv",))
    for label, args in (
        ("dim64", ("--concept-dim", 64)),
        ("dim256", ("--concept-dim", 256)),
        ("ortho001", ("--lambda-ortho", 0.01)),
        ("ortho01", ("--lambda-ortho", 0.1)),
    ):
        dim = 64 if label == "dim64" else 256 if label == "dim256" else 128
        lam = 0.01 if label == "ortho001" else 0.1 if label == "ortho01" else 0.05
        folder = f"d{dim}_lambda{lam:g}_eps0.1_iters5/evaluation_seed11/eps0.1_iters5"
        add("sensitivity_train_" + label, "BSPC_revision_experiments/sensitivity/sensitivity.py",
            ("--mode", "train", *args),
            (f"BSPC_revision_experiments/sensitivity/training_results/{folder}/record_predictions.csv",))
    add("sensitivity_statistics", "BSPC_revision_experiments/sensitivity/analyze_completed_sensitivity.py",
        expected=("BSPC_revision_experiments/sensitivity/completed_sensitivity_analysis/summary.json",))

    # This is the historical KFold implementation, including its original test step.
    add("original_fivefold_train_and_test", "train_kfold.py", expected=(
        "exp_kfold/kfold_metrics_summary.csv",
        *(f"exp_kfold/Fold_{fold}/test_predictions.csv" for fold in range(1, 6)),
    ))
    add("parameter_counts", "BSPC_revision_experiments/model_parameter_counts.py",
        expected=("BSPC_revision_experiments/model_parameter_counts.csv",))
    add("inspect_gamma", "BSPC_revision_experiments/inspect_gamma.py",
        expected=("BSPC_revision_experiments/gamma_value.txt",))
    add("grad_cam", "grad_cam_vis.py", expected=("interpretability_vis/All_Patients_CAM",))
    add("concept_error_cascade", "concept_correlation_analysis.py", expected=(
        "interpretability_vis/Concept_Error_Cascades/concept_error_cascade.csv",
        "interpretability_vis/Concept_Error_Cascades/concept_error_cascade.pdf",
    ))
    return result


def archive_targets():
    paths = [
        MODEL_ROOT / "checkpoints_advanced",
        MODEL_ROOT / "inference_results_combined",
        MODEL_ROOT / "inference_ablation_results",
        MODEL_ROOT / "exp_kfold",
        MODEL_ROOT / "interpretability_vis",
        REV / "multiseed_results",
        REV / "multiseed_evaluation",
        REV / "original_baseline_evaluation",
        SENS / "training_results",
        SENS / "fast_results_seed11",
        SENS / "completed_sensitivity_analysis",
    ]
    paths += [MODEL_ROOT / f"ablation_{name}" for name in SINGLE_ABLATIONS]
    paths += [MODEL_ROOT / "exp_baseline" / f"checkpoints_{name}"
              for name in (*LEGACY_BASELINES, *UNIFIED_BASELINES)]
    paths += [MODEL_ROOT / "exp_evaluation" / name
              for name in (*LEGACY_BASELINES, *UNIFIED_BASELINES, "Advanced_CMGC_Net", "Descriptor_Sum")]
    paths += [MODEL_ROOT / "exp_evaluation" / name for name in (
        "overall_comparison_roc.pdf", "overall_comparison_roc.png",
        "overall_comparison_pr.pdf", "overall_comparison_pr.png",
        "Concept_Accuracy.pdf", "Concept_Weighted_F1.pdf", "Evaluation Metrics.pdf",
    )]
    paths += [REV / name for name in (
        "biomarker_baseline_predictions.csv", "biomarker_baseline_results.json",
        "biomarker_baseline_summary.csv", "gamma_value.txt", "model_parameter_counts.csv",
    )]
    return paths


def preflight(require_gpu):
    for folder in (DATA_ROOT / 'augmented_dataset/train', DATA_ROOT / 'augmented_dataset/val',
                   DATA_ROOT / 'PreprocessedTestData'):
        if not folder.is_dir():
            raise FileNotFoundError(folder)
    for csv_path, count in ((TRAIN_CSV, 257), (TEST_CSV, 67)):
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or set(BIOMARKERS) - set(reader.fieldnames):
                raise ValueError(f"Missing clinical columns: {csv_path}")
            rows = list(reader)
        if len(rows) != count or len({row["English_Name"] for row in rows}) != count:
            raise ValueError(f"Unexpected record count or duplicate IDs: {csv_path}")
        for row in rows:
            for key in BIOMARKERS:
                try:
                    value = float(row[key])
                except ValueError as exc:
                    raise ValueError(f"Non-numeric {key} for {row['English_Name']} in {csv_path}") from exc
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite {key} for {row['English_Name']} in {csv_path}")
        if csv_path == TEST_CSV:
            def coded_value(row, key):
                value = float(row[key])
                if not math.isfinite(value) or not value.is_integer():
                    raise ValueError(f"Invalid {key} code for {row['English_Name']}: {row[key]}")
                return int(value)

            if Counter(coded_value(row, "Malignant") for row in rows) != {0: 56, 1: 11}:
                raise ValueError("Test labels differ from the existing evaluator's 56/11 assumption")
            if Counter(coded_value(row, "Internal_Echo") for row in rows) != {0: 23, 1: 17, 2: 4, 3: 23}:
                raise ValueError("Test echo codes differ from the existing evaluator's fixed check")
    for package in ("torch", "torchvision", "cv2", "timm", "numpy", "pandas",
                    "scipy", "sklearn", "matplotlib", "seaborn", "tqdm"):
        if importlib.util.find_spec(package) is None:
            raise RuntimeError(f"Missing Python package in {sys.executable}: {package}")
    if require_gpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required by the existing inference scripts")


def inputs_and_code(plan):
    files = {TRAIN_CSV, TEST_CSV, MODEL_ROOT / "project_paths.py", MODEL_ROOT / "advanced_models.py",
             Path(__file__).resolve(), MODEL_ROOT / "run_all_experiments.cmd",
             MODEL_ROOT / "exp_ablation/ablation_models.py",
             MODEL_ROOT / "exp_baseline/baseline_models.py",
             MODEL_ROOT / "exp_baseline/unified_baseline_models.py"}
    files.update(stage["script"] for stage in plan)
    return {str(path.resolve()): sha256(path) for path in sorted(files)}


def save_state(state):
    fd, tmp = tempfile.mkstemp(prefix="run_all_state.", suffix=".tmp", dir=str(MODEL_ROOT))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(state, stream, indent=2)
            stream.write("\n")
        os.replace(tmp, STATE)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def archive_previous(state):
    destination_root = ARCHIVE_ROOT / state["run_id"]
    for source in archive_targets():
        if not source.exists():
            continue
        if source.is_symlink() or not source.resolve().is_relative_to(ROOT.resolve()):
            raise RuntimeError(f"Unsafe archive source: {source}")
        destination = destination_root / source.relative_to(ROOT)
        if destination.exists():
            raise RuntimeError(f"Archive destination already exists: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
        print(f"ARCHIVED {source} -> {destination}", flush=True)
    state["archive_done"] = True
    save_state(state)


def relay_output(process, log):
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    pending_cr = ""
    while True:
        chunk = os.read(process.stdout.fileno(), 4096)
        if not chunk:
            break
        output = pending_cr + decoder.decode(chunk)
        pending_cr = "\r" if output.endswith("\r") else ""
        if pending_cr:
            output = output[:-1]
        output = output.replace("\r\n", "\n")
        sys.stdout.write(output)
        sys.stdout.flush()
        log.write(output)
    output = (pending_cr + decoder.decode(b"", final=True)).replace("\r\n", "\n")
    sys.stdout.write(output)
    sys.stdout.flush()
    log.write(output)


def run_stage(index, stage, state):
    for name, original_hash in state["hashes"].items():
        if sha256(ROOT / name) != original_hash:
            raise RuntimeError(f"Input or code changed during this run: {name}; use --fresh")
    for expected in stage["expected"]:
        if stage["name"] in state["completed"] and not expected.exists():
            raise FileNotFoundError(f"Completed stage lost its output: {expected}")
    if stage["name"] in state["completed"]:
        print(f"SKIP {index}: {stage['name']} (completed in this run)", flush=True)
        return
    if stage["name"] == "train_baseline_LateFusion":
        source = MODEL_ROOT / "exp_baseline/checkpoints_LateFusion"
        if source.exists() and not (source / "latest_checkpoint.pth").exists():
            if source.is_symlink() or not source.resolve().is_relative_to(ROOT.resolve()):
                raise RuntimeError(f"Unsafe failed-run archive source: {source}")
            destination = (ARCHIVE_ROOT / state["run_id"] / "failed_stages" /
                           ("checkpoints_LateFusion_amp_" + uuid4().hex[:8]))
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
            print(f"ARCHIVED incomplete LateFusion weights: {destination}", flush=True)
    command = [sys.executable, "-u", str(stage["script"]), *stage["args"]]
    log_path = LOG_ROOT / state["run_id"] / f"{index:02d}_{stage['name']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"START {index}: {stage['name']}", flush=True)
    with log_path.open("a", encoding="utf-8", newline="") as log:
        log.write("COMMAND " + subprocess.list2cmdline(command) + "\n")
        log.flush()
        child_env = os.environ.copy()
        child_env["PYTHONIOENCODING"] = "utf-8"
        child_env["TQDM_ASCII"] = " #"
        with subprocess.Popen(command, cwd=str(stage["script"].parent), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, bufsize=0, env=child_env) as process:
            relay_output(process, log)
            code = process.wait()
    if code:
        raise RuntimeError(f"Stage {stage['name']} failed with exit code {code}; see {log_path}")
    missing = [str(path) for path in stage["expected"] if not path.exists()]
    if missing:
        raise RuntimeError(f"Stage {stage['name']} finished without expected outputs: {missing}")
    state["completed"].append(stage["name"])
    save_state(state)
    print(f"DONE {index}: {stage['name']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Check inputs and print commands; do not write or train")
    parser.add_argument("--fresh", action="store_true", help="Archive earlier outputs and begin all stages again")
    args = parser.parse_args()
    plan = stages()
    preflight(require_gpu=not args.dry_run)
    hashes = inputs_and_code(plan)
    if args.dry_run:
        print(f"Python: {sys.executable}\nStages: {len(plan)}\nOriginal fivefold: train_kfold.py (unchanged)")
        print(f"Existing output paths to archive on a fresh run: {sum(p.exists() for p in archive_targets())}")
        for index, stage in enumerate(plan, 1):
            print(f"{index:02d} {stage['name']}: " + subprocess.list2cmdline(
                [sys.executable, "-u", str(stage["script"]), *stage["args"]]))
        print("Dry run only; no files changed and no models started.")
        return

    if STATE.exists() and not args.fresh:
        state = json.loads(STATE.read_text(encoding="utf-8"))
        changed = {name for name in set(state["hashes"]) | set(hashes)
                   if state["hashes"].get(name) != hashes.get(name)}
        display_only = {str(Path("advanced_model") / "run_all_experiments.py"),
                        str(Path("advanced_model") / "run_all_experiments.cmd")}
        trainer_key = str(Path("advanced_model") / "exp_baseline/train_unified_baseline.py")
        trainer_migration = (
            trainer_key in changed
            and "train_baseline_LateFusion" not in state["completed"]
            and state["hashes"].get(trainer_key) ==
            "39a0414579d261309876153ff76d825f06c1ec38f4dfd11d0d2716f6f3c96b71"
            and hashes.get(trainer_key) ==
            "4eabe25aa00a616a503a5cde1775c92e00028f41a4a38baab768b5e92188f0d1"
        )
        ablation_key = str(Path("advanced_model") / "exp_ablation/train_ablation.py")
        ablation_resume_migration = (
            ablation_key in changed
            and "sensitivity_train_ortho01" not in state["completed"]
            and state["hashes"].get(ablation_key) ==
            "2e96270a1a0ab606d9df252f5caee6b4a83e46aced8ebe72777c4ae528413516"
            and hashes.get(ablation_key) ==
            "38eb380ffb27fb820881cefbc135423ad7621a70928f96aa2cd70c22596cec14"
        )
        concept_key = str(Path("advanced_model") / "concept_correlation_analysis.py")
        concept_column_migration = (
            concept_key in changed
            and "concept_error_cascade" not in state["completed"]
            and state["hashes"].get(concept_key) ==
            "d9aefaf695fd54c43f42be6567189922a55905f2e3d890768cfe4093402c7a5b"
            and hashes.get(concept_key) ==
            "fbd834faf4eb0654339a4985f98bb82f11a244d6dc46f2baaa978902c41451fd"
        )
        allowed_migrations = ({trainer_key} if trainer_migration else set())
        if ablation_resume_migration:
            allowed_migrations.add(ablation_key)
        if concept_column_migration:
            allowed_migrations.add(concept_key)
        if changed - display_only - allowed_migrations:
            raise RuntimeError("Input CSV or model code changed since this run began; use --fresh")
        if changed:
            if trainer_migration:
                state.setdefault("migrations", []).append({
                    "reason": "LateFusion FP32 and optimizer-checkpoint stability fix",
                    "trainer_before": state["hashes"][trainer_key],
                    "trainer_after": hashes[trainer_key],
                    "already_completed_stages": list(state["completed"]),
                })
            if ablation_resume_migration:
                state.setdefault("migrations", []).append({
                    "reason": "Load ablation checkpoint on CPU to restore CPU RNG state",
                    "trainer_before": state["hashes"][ablation_key],
                    "trainer_after": hashes[ablation_key],
                    "already_completed_stages": list(state["completed"]),
                })
            if concept_column_migration:
                state.setdefault("migrations", []).append({
                    "reason": "Match concept error analysis to inference CSV columns",
                    "script_before": state["hashes"][concept_key],
                    "script_after": hashes[concept_key],
                    "already_completed_stages": list(state["completed"]),
                })
            state["hashes"] = hashes
            save_state(state)
            print("Accepted audited code fix; clinical inputs are unchanged.")
        if state["stage_names"] != [stage["name"] for stage in plan]:
            raise RuntimeError("Stage plan changed since this run began; use --fresh")
    else:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
        if STATE.exists():
            old_state = ARCHIVE_ROOT / run_id / "prior_state.json"
            old_state.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(STATE), str(old_state))
        state = {"run_id": run_id, "hashes": hashes,
                 "stage_names": [stage["name"] for stage in plan],
                 "archive_done": False, "completed": []}
        save_state(state)
    if not state["archive_done"]:
        archive_previous(state)
    for index, stage in enumerate(plan, 1):
        run_stage(index, stage, state)
    print("ALL COMPLETE. Review metrics before updating the manuscript.", flush=True)


if __name__ == "__main__":
    main()
