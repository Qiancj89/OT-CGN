"""Count trainable parameters for OT-CGN and the principal comparison models."""

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[1]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT


import gc
import os
import sys
from pathlib import Path

import pandas as pd


MODEL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL_ROOT))
sys.path.insert(0, str(MODEL_ROOT / "exp_baseline"))

from advanced_models import Advanced_CMGC_Net
from exp_baseline.baseline_models import (
    Standard_UNet,
    UNetPlusPlus,
    MTL_ConvNeXt_Vanilla,
)
from exp_baseline.unified_baseline_models import (
    Fusion_GCN_Baseline,
    MTANet_Baseline,
    NMTNet_Baseline,
    RMTLNet_Baseline,
)


CLASSES = [4, 2, 2, 2, 2, 2, 2]
MODELS = {
    "UNet": Standard_UNet,
    "UNetPlusPlus": UNetPlusPlus,
    "MTL_Vanilla": MTL_ConvNeXt_Vanilla,
    "EarlyFusion": lambda: Fusion_GCN_Baseline(num_classes_list=CLASSES, fusion_type="early"),
    "MTANet": MTANet_Baseline,
    "NMTNet": NMTNet_Baseline,
    "RMTLNet": RMTLNet_Baseline,
    "OT-CGN": lambda: Advanced_CMGC_Net(num_classes_list=CLASSES, bm_dim=10),
}


def main():
    rows = []
    for name, constructor in MODELS.items():
        model = constructor()
        total = sum(parameter.numel() for parameter in model.parameters())
        trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        rows.append({"Model": name, "Parameters": total, "Trainable_parameters": trainable, "Parameters_M": total / 1e6})
        del model
        gc.collect()
    output = Path(__file__).with_name("model_parameter_counts.csv")
    pd.DataFrame(rows).to_csv(output, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
