"""Export model probabilities, concepts, and blinded segmentation overlays.

The overlays show only the frozen model prediction in green. They never show the
reference mask or pathology label, so they can be placed in aided reader packets.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[2]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT


import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from model_tools import CONCEPTS, NUM_CLASSES, ROOT, TestDataset, configure_determinism, load_full_model, sha256, write_protocol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "reader_aid")
    args = parser.parse_args()
    configure_determinism()
    args.output.mkdir(parents=True, exist_ok=True)
    overlay_root = args.output / "overlays"
    overlay_root.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = (
        CODE_ROOT / 'BSPC_revision_experiments' / 'multiseed_results' / f'Full_seed{args.seed}' / 'best_combined_model.pth'
    )
    model = load_full_model(checkpoint, device)
    train_csv = DATA_ROOT / 'advanced_clinical_data.csv'
    test_csv = DATA_ROOT / 'advanced_test_clinical_data.csv'
    dataset = TestDataset(str(DATA_ROOT / 'PreprocessedTestData'), str(test_csv), str(train_csv))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    rows = []

    with torch.inference_mode():
        for index, batch in enumerate(loader, start=1):
            inputs = [batch[key].to(device) for key in ["pb", "pc", "ubs", "uv", "bm"]]
            output = model(*inputs)
            probability = float(torch.sigmoid(output[4]).item())
            mask = torch.sigmoid(output[0][0, 0]).cpu().numpy()
            image = np.ascontiguousarray((batch["pc"][0].numpy().transpose(1, 2, 0) * 255).astype(np.uint8))
            contours, _ = cv2.findContours((mask > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contours, -1, (0, 255, 0), 2)
            record, image_name = batch["patient"][0], batch["pc_f"][0]
            record_dir = overlay_root / record
            record_dir.mkdir(exist_ok=True)
            overlay_name = f"{Path(image_name).stem}_model_overlay.png"
            cv2.imwrite(str(record_dir / overlay_name), image)

            row = {"Record": record, "Image": image_name, "Prob": probability, "Overlay": overlay_name}
            for concept, class_count, logits in zip(CONCEPTS, NUM_CLASSES, output[3]):
                probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
                row[f"{concept}_Pred"] = int(probabilities.argmax())
                for class_index in range(class_count):
                    row[f"{concept}_Prob{class_index}"] = float(probabilities[class_index])
            rows.append(row)
            if index % 25 == 0:
                print(f"{index}/{len(dataset)} images", flush=True)

    pd.DataFrame(rows).to_csv(args.output / "reader_model_predictions.csv", index=False)
    write_protocol(
        args.output / "protocol.json",
        {
            "seed": args.seed,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256(checkpoint),
            "records": int(pd.DataFrame(rows).Record.nunique()),
            "images": len(rows),
            "overlay": "Green contour is the frozen model's thresholded main segmentation probability; no reference mask is shown.",
        },
    )
    print(f"Reader-aid material written to {args.output}")


if __name__ == "__main__":
    main()
