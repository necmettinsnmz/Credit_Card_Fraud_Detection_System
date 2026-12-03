"""Configuration paths, feature schema, and model metadata loaders."""

from __future__ import annotations

import json
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
TEMPLATES_DIR = PROJECT_ROOT / "templates"

MODEL_PATH = MODELS_DIR / "autoencoder.pt"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
METADATA_PATH = MODELS_DIR / "metadata.json"

PCA_FEATURES: list[str] = [f"V{i}" for i in range(1, 29)]
FEATURES: list[str] = [*PCA_FEATURES, "Amount", "Hour"]
INPUT_DIM: int = len(FEATURES)

DEFAULT_THRESHOLD: float = 0.623133


def load_metadata(metadata_path: Path = METADATA_PATH) -> dict:
    """Load training metadata JSON if present, returning an empty dict otherwise."""
    if not metadata_path.exists():
        return {}
    with metadata_path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def load_threshold(metadata_path: Path = METADATA_PATH) -> float:
    """Return the calibrated anomaly threshold from metadata or the default value."""
    metadata = load_metadata(metadata_path)
    threshold = metadata.get("threshold", DEFAULT_THRESHOLD)
    return float(threshold)
