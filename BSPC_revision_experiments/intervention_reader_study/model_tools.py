"""Shared, read-only model utilities for revision intervention experiments."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[2]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT


import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = CODE_ROOT
EXPERIMENT_ROOT = CODE_ROOT / 'BSPC_revision_experiments'
ABLATION_CODE = CODE_ROOT / 'exp_ablation'
sys.path.insert(0, str(ABLATION_CODE))

import ablation_models as models  # noqa: E402
from inference_ablation import TruePatientLevelDataset as TestDataset  # noqa: E402
from train_ablation import TruePatientLevelDataset as DevelopmentDataset  # noqa: E402

CONCEPTS = [
    "Internal_Echo",
    "Morphology",
    "Boundary",
    "Solid",
    "Separation",
    "Nipple",
    "Blood_Flow",
]
NUM_CLASSES = [4, 2, 2, 2, 2, 2, 2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_full_model(checkpoint: Path, device: torch.device):
    """Load a Full checkpoint without trying to download ImageNet weights."""
    constructor = models.convnext_tiny
    with patch.object(models, "convnext_tiny", side_effect=lambda **_: constructor(weights=None)):
        model = models.Model_Full()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def encode_nodes(model, pb, pc, ubs, uv, bm):
    """Reproduce Model_Full up to its nine graph nodes."""
    batch_size, bag_size = pc.shape[0], ubs.shape[1]
    feat_b = model.enc_b(pb)
    feat_c = model.enc_c(pc)
    feat_c_aligned = model.sa_ot(feat_b, feat_c)
    bag_flat = model.enc_b(ubs.reshape(-1, 3, 256, 256))
    bag_gap = F.adaptive_avg_pool2d(bag_flat, (1, 1)).reshape(batch_size, bag_size, 768)
    attention = F.softmax(
        model.mil_attn(bag_gap).masked_fill(uv.unsqueeze(-1) == 0, -100.0), dim=1
    )
    bag_feature = torch.sum(attention * bag_gap, dim=1)
    paired_feature = F.adaptive_avg_pool2d(feat_c_aligned, (1, 1)).reshape(batch_size, -1)
    global_feature = torch.cat([paired_feature, bag_feature], dim=1)
    concepts = torch.stack(model.concept_gen(global_feature), dim=1)
    diagnosis = model.global_gen(global_feature).unsqueeze(1)
    biomarker = model.bm_gen(bm).unsqueeze(1)
    nodes = torch.cat([concepts, diagnosis, biomarker], dim=1)
    return nodes, feat_c_aligned


def classify_nodes(model, nodes):
    adjacency = F.softmax(model.adj_matrix.expand(nodes.shape[0], -1, -1), dim=-1)
    graph = model.gcn2(model.gcn1(nodes, adjacency), adjacency)
    return model.mal_head(graph.reshape(nodes.shape[0], -1))


def binary_metrics(y_true, y_prob):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob > 0.5).astype(int)
    result = {
        "N": int(len(y_true)),
        "Positive": int(y_true.sum()),
        "AUC": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else np.nan,
        "AP": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else np.nan,
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "Specificity": float(((y_pred == 0) & (y_true == 0)).sum() / max(1, (y_true == 0).sum())),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "Brier": float(np.mean((y_prob - y_true) ** 2)),
    }
    return result


def write_protocol(path: Path, payload: dict):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def configure_determinism(seed: int = 20260916):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def aggregate_record_predictions(image_frame: pd.DataFrame, group_columns: list[str]):
    return (
        image_frame.groupby(group_columns + ["Record"], sort=True, dropna=False)
        .agg(GT=("GT", "first"), Prob=("Prob", "mean"))
        .reset_index()
    )
