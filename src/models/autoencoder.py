"""
Anomaly detection via Autoencoder + Isolation Forest.

Autoencoder trained on LEGIT transactions only.
High reconstruction error = anomaly (fraud pattern not seen in training).
Purpose: catch zero-day fraud patterns not in labelled training data.
Score feeds meta-learner ONLY — never standalone block (FPR too high).

AEPS variant: same architecture but trained on AEPS quality metadata
(NOT raw biometric — Aadhaar Act §29).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


# ── Autoencoder ───────────────────────────────────────────────────────────────

class FraudAutoencoder(nn.Module):
    """
    Encoder: input→128→64→32
    Decoder: 32→64→128→input
    Trained on legit transactions only.
    Reconstruction error = anomaly score.
    """

    def __init__(self, input_dim: int = 40) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Mean squared error per sample."""
        recon = self.forward(x)
        return ((x - recon) ** 2).mean(dim=1)


# ── Training ──────────────────────────────────────────────────────────────────

def train_autoencoder(
    X_legit: np.ndarray,    # ONLY legitimate transactions (no fraud)
    input_dim: int = 40,
    epochs: int = 50,
    batch_size: int = 1024,
    learning_rate: float = 1e-3,
    device_str: str = "cpu",
) -> FraudAutoencoder:
    """Train autoencoder on legitimate transactions only."""
    device = torch.device(device_str)
    model = FraudAutoencoder(input_dim=input_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    criterion = nn.MSELoss()

    X_t = torch.FloatTensor(X_legit).to(device)

    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(X_t))
        epoch_loss = 0.0
        for start in range(0, len(X_t), batch_size):
            idx = indices[start:start + batch_size]
            xb = X_t[idx]
            optimizer.zero_grad()
            loss = criterion(model(xb), xb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            import mlflow
            mlflow.log_metric("ae_train_loss", epoch_loss / (len(X_t) // batch_size), step=epoch)

    return model


# ── Anomaly scoring ───────────────────────────────────────────────────────────

class AutoencoderScorer:
    """
    Wraps trained autoencoder for inference.
    Converts reconstruction error → [0,1] score via Beta-CDF calibration.
    """

    def __init__(
        self,
        model: FraudAutoencoder,
        threshold_percentile: float = 95.0,
        feature_names: Optional[list[str]] = None,
    ) -> None:
        self._model = model
        self._model.eval()
        self._threshold = 0.0  # set by calibrate()
        self.feature_names = feature_names or []

    def calibrate(self, X_legit_val: np.ndarray) -> float:
        """Set threshold at 95th percentile of legit reconstruction errors."""
        with torch.no_grad():
            X_t = torch.FloatTensor(X_legit_val)
            errors = self._model.reconstruction_error(X_t).numpy()
        self._threshold = float(np.percentile(errors, 95))
        return self._threshold

    def score(self, X: np.ndarray) -> np.ndarray:
        """
        Returns anomaly score in [0,1].
        1.0 = high anomaly (error >> threshold), 0.0 = normal.
        """
        with torch.no_grad():
            X_t = torch.FloatTensor(X)
            errors = self._model.reconstruction_error(X_t).numpy()

        if self._threshold > 0:
            # Sigmoid normalisation: score = sigmoid((error - threshold) / threshold)
            norm = (errors - self._threshold) / max(self._threshold, 1e-6)
            scores = 1.0 / (1.0 + np.exp(-norm))
        else:
            scores = np.clip(errors / (np.max(errors) + 1e-6), 0.0, 1.0)

        return scores

    def score_single(self, features: dict[str, float]) -> float:
        X = np.array([[features.get(f, 0.0) for f in self.feature_names]])
        return float(self.score(X)[0])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self._model.state_dict(),
            "threshold": self._threshold,
            "feature_names": self.feature_names,
            "input_dim": self._model.encoder[0].in_features,
        }, str(path))

    @classmethod
    def load(cls, path: Path) -> "AutoencoderScorer":
        ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
        model = FraudAutoencoder(input_dim=ckpt["input_dim"])
        model.load_state_dict(ckpt["state_dict"])
        scorer = cls(model, feature_names=ckpt.get("feature_names", []))
        scorer._threshold = ckpt.get("threshold", 0.0)
        return scorer


# ── AEPS biometric quality autoencoder (separate model) ───────────────────────

AEPS_AE_FEATURES = [
    "biometric_quality_score",
    "biometric_attempt_count",
    "session_duration_seconds",
    "biometric_quality_is_perfect",
    "session_too_short",
    "biometric_single_attempt_success",
    "agent_biometric_success_rate",
    "agent_txn_count_1h",
    "agent_unique_customers_1h",
]


def build_aeps_autoencoder() -> FraudAutoencoder:
    """Autoencoder for AEPS biometric QUALITY metadata (NOT raw biometric)."""
    return FraudAutoencoder(input_dim=len(AEPS_AE_FEATURES))


def build_aeps_scorer() -> AutoencoderScorer:
    """
    Ready-to-use AEPS anomaly scorer wired to AEPS_AE_FEATURES.
    Call .calibrate(X_legit_val) after loading trained weights.
    Aadhaar Act §29 compliant: only quality metadata, no raw biometric.
    """
    return AutoencoderScorer(
        model=build_aeps_autoencoder(),
        feature_names=AEPS_AE_FEATURES,
    )
