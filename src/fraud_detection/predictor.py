"""Inference service wrapping model loading, scaling, scoring, and feature attribution."""

from __future__ import annotations

import logging
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from fraud_detection.config import (
    FEATURES,
    INPUT_DIM,
    METADATA_PATH,
    MODEL_PATH,
    SCALER_PATH,
    load_threshold,
)
from fraud_detection.model import Autoencoder
from fraud_detection.preprocessing import validate_payload

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PredictionResult:
    """Structured fraud prediction with reconstruction error and top contributing features."""

    is_fraud: bool
    reconstruction_error: float
    risk_score: float
    threshold: float
    top_contributing_features: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction result into a JSON-compatible dictionary."""
        return asdict(self)


class FraudPredictor:
    """Loads trained Autoencoder artifacts and scores transactions by reconstruction MSE."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        scaler_path: Path = SCALER_PATH,
        metadata_path: Path = METADATA_PATH,
        threshold: float | None = None,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.threshold = float(threshold) if threshold is not None else load_threshold(metadata_path)
        self.model = self._load_model(model_path)
        self.scaler = self._load_scaler(scaler_path)

    def _load_model(self, model_path: Path) -> Autoencoder:
        if not model_path.exists():
            raise FileNotFoundError(f"Model weights not found at {model_path}")
        model = Autoencoder(input_dim=INPUT_DIM).to(self.device)
        state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        logger.info("Loaded Autoencoder weights from %s", model_path)
        return model

    def _load_scaler(self, scaler_path: Path) -> Any:
        if not scaler_path.exists():
            raise FileNotFoundError(f"Feature scaler not found at {scaler_path}")
        with scaler_path.open("rb") as fp:
            scaler = pickle.load(fp)
        logger.info("Loaded feature scaler from %s", scaler_path)
        return scaler

    def _compute_risk_score(self, mse: float) -> float:
        """Heuristic risk score in [0, 100] where threshold maps to 50%."""
        raw_pct = (mse / (self.threshold * 2.0)) * 100.0
        return round(float(np.clip(raw_pct, 0.0, 100.0)), 2)

    @staticmethod
    def _top_contributors(squared_errors: np.ndarray, top_k: int = 3) -> list[dict[str, Any]]:
        total_err = float(np.sum(squared_errors))
        top_indices = np.argsort(squared_errors)[::-1][:top_k]
        contributors = []
        for idx in top_indices:
            err = float(squared_errors[idx])
            share = (err / total_err * 100.0) if total_err > 0 else 0.0
            contributors.append(
                {
                    "feature": FEATURES[idx],
                    "squared_error": round(err, 6),
                    "contribution_pct": round(share, 2),
                }
            )
        return contributors

    def predict(self, transaction: Mapping[str, Any]) -> PredictionResult:
        """Score a single transaction mapping and return a PredictionResult."""
        return self.predict_batch([transaction])[0]

    def predict_batch(self, transactions: Sequence[Mapping[str, Any]]) -> list[PredictionResult]:
        """Score a sequence of transaction mappings in a single vectorized forward pass."""
        if not transactions:
            return []

        rows = [validate_payload(tx) for tx in transactions]
        features_array = np.asarray(rows, dtype=np.float64)
        scaled = self.scaler.transform(features_array)
        input_tensor = torch.tensor(scaled, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            reconstructed = self.model(input_tensor).cpu().numpy()

        scaled_f32 = input_tensor.cpu().numpy()
        per_feature_sq_err = (scaled_f32 - reconstructed) ** 2
        mses = np.mean(per_feature_sq_err, axis=1)

        results: list[PredictionResult] = []
        for idx, mse_val in enumerate(mses):
            mse_float = float(mse_val)
            results.append(
                PredictionResult(
                    is_fraud=mse_float > self.threshold,
                    reconstruction_error=round(mse_float, 6),
                    risk_score=self._compute_risk_score(mse_float),
                    threshold=self.threshold,
                    top_contributing_features=self._top_contributors(per_feature_sq_err[idx]),
                )
            )
        return results
