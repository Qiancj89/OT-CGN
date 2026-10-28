"""Prepare de-identified, counterbalanced reader-study case packets.

This script never places pathology labels in reader-facing folders. The linkage key
is written under COORDINATOR_ONLY and must be kept by a study coordinator.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[2]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT


import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from model_tools import CONCEPTS, NUM_CLASSES, ROOT


def aggregate_model_output(path: Path):
    images = pd.read_csv(path)
    aggregation = {"Prob": "mean"}
    for concept, class_count in zip(CONCEPTS, NUM_CLASSES):
        for class_index in range(class_count):
            aggregation[f"{concept}_Prob{class_index}"] = "mean"
    records = images.groupby("Record", sort=True).agg(aggregation)
    for concept, class_count in zip(CONCEPTS, NUM_CLASSES):
        columns = [f"{concept}_Prob{index}" for index in range(class_count)]
        records[f"{concept}_Pred"] = records[columns].to_numpy().argmax(axis=1)
    return records


def model_text(record):
    lines = [
        "Model assistance information",
        f"Malignancy probability: {100 * record['Prob']:.1f}%",
        "Seven concept outputs (model predictions, not pathology results):",
    ]
    for concept in CONCEPTS:
        value = int(record[f"{concept}_Pred"])
        if concept == "Internal_Echo":
            lines.append(f"- {concept}: model index {value}, clinical code {value + 1}")
        else:
            lines.append(f"- {concept}: {value}")
    lines.extend(
        [
            "Make an independent assessment. Do not copy model outputs as the final diagnosis.",
            "Pathology results and original record identifiers are not shown in this folder.",
        ]
    )
    return "\n".join(lines) + "\n"


def copy_case_images(source: Path, destination: Path):
    original = source / "Original"
    if not original.is_dir():
        raise FileNotFoundError(original)
    target = destination / "Images"
    target.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(sorted(p for p in original.iterdir() if p.is_file()), start=1):
        shutil.copy2(image, target / f"Image_{index:02d}{image.suffix.lower()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--readers", nargs="+", default=["Reader_A", "Reader_B", "Reader_C"])
    parser.add_argument("--seed", type=int, default=20260916)
    parser.add_argument("--include-model-text", action="store_true",
                        help="Include probability/concept text, which was NOT displayed in the reported study")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT / 'PreprocessedTestData')
    parser.add_argument("--test-csv", type=Path, default=DATA_ROOT / 'advanced_test_clinical_data.csv')
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path(__file__).resolve().parent / "reader_aid" / "reader_model_predictions.csv",
    )
    parser.add_argument(
        "--overlays",
        type=Path,
        default=Path(__file__).resolve().parent / "reader_aid" / "overlays",
    )
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "reader_packets")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    clinical = pd.read_csv(args.test_csv)
    if not clinical.English_Name.is_unique:
        raise ValueError("English_Name must be unique in the test CSV")
    names = sorted(clinical.English_Name.astype(str))
    shuffled = list(rng.permutation(names))
    mapping = {name: f"C{index:03d}" for index, name in enumerate(shuffled, start=1)}
    model = aggregate_model_output(args.predictions)
    if not args.overlays.is_dir():
        raise FileNotFoundError(
            f"Model overlays not found at {args.overlays}. Run export_reader_aid.cmd first."
        )
    missing = sorted(set(names) - set(model.index))
    if missing:
        raise ValueError(f"Missing model predictions for {missing}")

    coordinator = clinical.copy()
    coordinator.insert(0, "Case_ID", coordinator.English_Name.map(mapping))
    coordinator["Internal_Echo_1_4"] = coordinator.Internal_Echo.astype(int) + 1
    coordinator_dir = args.output / "COORDINATOR_ONLY"
    coordinator_dir.mkdir(exist_ok=True)
    coordinator.to_csv(coordinator_dir / "case_key_with_ground_truth.csv", index=False)

    schedule_rows = []
    for reader_index, reader in enumerate(args.readers):
        reader_rng = np.random.default_rng(args.seed + 1009 * (reader_index + 1))
        aided_first = set(reader_rng.choice(names, size=len(names) // 2, replace=False))
        for session in [1, 2]:
            order = list(reader_rng.permutation(names))
            session_dir = args.output / reader / f"Session_{session}"
            session_dir.mkdir(parents=True, exist_ok=True)
            session_rows = []
            for sequence, name in enumerate(order, start=1):
                first_mode = "Aided" if name in aided_first else "Unaided"
                mode = first_mode if session == 1 else ("Unaided" if first_mode == "Aided" else "Aided")
                case_id = mapping[name]
                case_dir = session_dir / f"{sequence:03d}_{case_id}_{mode}"
                copy_case_images(args.data_root / name, case_dir)
                if mode == "Aided":
                    if args.include_model_text:
                        (case_dir / "model_output.txt").write_text(model_text(model.loc[name]), encoding="utf-8")
                    overlay_source = args.overlays / name
                    overlay_target = case_dir / "Model_Overlays"
                    overlay_target.mkdir(exist_ok=True)
                    overlays = sorted(path for path in overlay_source.glob("*_model_overlay.png") if path.is_file())
                    if not overlays:
                        raise FileNotFoundError(f"No model overlay found for {name}")
                    for overlay_index, overlay in enumerate(overlays, start=1):
                        shutil.copy2(overlay, overlay_target / f"Overlay_{overlay_index:02d}.png")
                row = {
                    "Reader_ID": reader,
                    "Session": session,
                    "Sequence": sequence,
                    "Case_ID": case_id,
                    "Mode": mode,
                }
                schedule_rows.append(row)
                session_rows.append(row)
            pd.DataFrame(session_rows).to_csv(session_dir / "rating_form.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(schedule_rows).to_csv(
        coordinator_dir / "reader_schedule.csv", index=False, encoding="utf-8-sig"
    )
    (args.output / "READ_ME.txt").write_text(
        "Inspect all images for burned-in names or hospital identifiers. De-identify them before release to readers.\n"
        "COORDINATOR_ONLY must remain with the study coordinator and must not be sent to readers.\n"
        "Allow a 2-4 week washout between sessions. Readers must not retain answers between sessions.\n",
        encoding="utf-8",
    )
    print(f"Reader packets written to {args.output}")


if __name__ == "__main__":
    main()
