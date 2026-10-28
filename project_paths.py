"""Filesystem locations for the public source distribution."""

import os
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("OTGCN_DATA_ROOT", str(CODE_ROOT / "data"))).expanduser().resolve()
