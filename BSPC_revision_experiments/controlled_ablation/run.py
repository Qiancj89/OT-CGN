"""Train matched-input ablations, then evaluate them against existing Full seeds.

The process is resumable: rerun this file after interruption. Each training
stage uses train_ablation.py's latest_checkpoint.pth when available.
"""

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[2]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT


import argparse
import hashlib
import json
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


HERE = Path(__file__).resolve().parent
REV = HERE.parent
MODEL_ROOT = REV.parent
TRAIN_RESULTS = REV / "multiseed_results"
SEEDS = (11, 29, 47)
VARIANTS = ("No_Transport", "No_BM_Input")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_inputs():
    baseline = REV / "multiseed_evaluation" / "Full_seed11" / "completed.json"
    manifest = json.loads(baseline.read_text(encoding="utf-8"))["manifest"]
    for filename, key in (
        ("advanced_clinical_data.csv", "train_csv_sha256"),
        ("advanced_test_clinical_data.csv", "test_csv_sha256"),
    ):
        actual = sha256(DATA_ROOT / filename)
        if actual != manifest[key]:
            raise RuntimeError(f"{filename} differs from the existing Full-seed data")
    for seed in SEEDS:
        checkpoint = TRAIN_RESULTS / f"Full_seed{seed}" / "best_combined_model.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)


def train(log):
    script = MODEL_ROOT / "exp_ablation" / "train_ablation.py"
    for seed in SEEDS:
        for variant in VARIANTS:
            print(f"START {variant} seed {seed}", flush=True)
            cmd = [
                sys.executable, "-u", str(script), "--model", variant,
                "--seed", str(seed), "--epochs", "200", "--save-root",
                str(TRAIN_RESULTS), "--resume",
            ]
            subprocess.run(
                cmd, cwd=MODEL_ROOT, check=True, stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            checkpoint = TRAIN_RESULTS / f"{variant}_seed{seed}" / "best_combined_model.pth"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            print(f"DONE {variant} seed {seed}", flush=True)


def evaluate():
    sys.path.insert(0, str(REV))
    import evaluate_multiseed as evaluator

    evaluator.VARIANTS = ["Full", *VARIANTS]
    evaluator.SEEDS = list(SEEDS)
    evaluator.OUT = HERE / "evaluation"
    evaluator.OUT.mkdir(parents=True, exist_ok=True)
    evaluator.evaluate(argparse.Namespace(batch_size=2, variants=evaluator.VARIANTS, seeds=SEEDS))
    evaluator.aggregate()
    print(f"Completed statistics: {evaluator.OUT / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", "train", "evaluate"), default="all")
    args = parser.parse_args()
    with (HERE / "run.log").open("a", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            print(f"RUN mode={args.mode}", flush=True)
            check_inputs()
            if args.mode in ("all", "train"):
                train(log)
            if args.mode in ("all", "evaluate"):
                evaluate()


if __name__ == "__main__":
    main()
