"""Fast architecture checks for the matched-input controls; no training."""

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[2]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT


import hashlib
import sys
from pathlib import Path
from unittest.mock import patch

import torch


MODEL_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MODEL_ROOT / "exp_ablation"))
import ablation_models as models


def fingerprint(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode("ascii"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def main():
    block = models.SpatialAlignedOT(dim=8)
    block.use_transport = False
    block.gamma.data.fill_(0.25)
    b = torch.randn(1, 8, 2, 2)
    c = torch.randn(1, 8, 2, 2)
    assert torch.allclose(block(b, c), c + 0.25 * b)

    original = models.convnext_tiny
    with patch.object(models, "convnext_tiny", side_effect=lambda **kw: original(weights=None)):
        hashes = {}
        counts = {}
        for name in ("Full", "No_BM_Input", "No_Transport"):
            torch.manual_seed(11)
            model = getattr(models, "Model_" + name)()
            hashes[name] = fingerprint(model)
            counts[name] = sum(p.numel() for p in model.parameters())
            if name == "No_BM_Input":
                assert not model.use_biomarker_input
            if name == "No_Transport":
                assert not model.sa_ot.use_transport
            del model
    assert len(set(hashes.values())) == 1, hashes
    assert len(set(counts.values())) == 1, counts
    print(f"Matched initialization and parameter count: {counts['Full']:,}")


if __name__ == "__main__":
    main()
