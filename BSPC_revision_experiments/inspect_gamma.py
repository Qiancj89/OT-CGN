"""Read the trained SA-OT residual coefficient from a checkpoint."""

import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[1]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT


import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default=str(CODE_ROOT / 'checkpoints_advanced' / 'best_combined_model.pth'),
    )
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    matches = {key: float(value.item()) for key, value in state.items() if key.endswith("sa_ot.gamma")}
    if not matches:
        raise KeyError("No parameter ending in 'sa_ot.gamma' was found")
    output = Path(__file__).with_name("gamma_value.txt")
    output.write_text("\n".join(f"{key}={value:.9f}" for key, value in matches.items()) + "\n", encoding="utf-8")
    print(output.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
