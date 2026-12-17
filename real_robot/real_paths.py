"""Path bootstrap for the minimal Sound2Place real-robot package."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
SAC_TRAIN_DIR = PROJECT_ROOT / "sac_train"
HARDWARE_DIR = HERE / "hardware"
LOCAL_POSITIONS_JSON = HERE / "positions.json"


def _ensure_on_path(path: Path) -> None:
    value = str(path)
    if path.exists() and value not in sys.path:
        sys.path.insert(0, value)


_ensure_on_path(SAC_TRAIN_DIR)
_ensure_on_path(HARDWARE_DIR)


def positions_json_path() -> Path:
    return LOCAL_POSITIONS_JSON


def default_checkpoint_path() -> Path:
    candidates = (
        SAC_TRAIN_DIR / "checkpoints" / "sac_best.pt",
        SAC_TRAIN_DIR / "checkpoints" / "sac_early_stop.pt",
        PROJECT_ROOT / "sac_best.pt",
        PROJECT_ROOT / "sac_early_stop.pt",
    )
    return next((p for p in candidates if p.exists()), candidates[0])


__all__ = [
    "HERE",
    "PROJECT_ROOT",
    "SAC_TRAIN_DIR",
    "HARDWARE_DIR",
    "positions_json_path",
    "default_checkpoint_path",
]
