"""External, operator-supplied assets and private working directories."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PLAN = REPO / "configs/surface"
ASSETS = Path(os.environ.get("CODEC_INPUTS", "assets")).resolve()
OUT = Path(os.environ.get("CODEC_WORK", "work")).resolve()
N = 32
