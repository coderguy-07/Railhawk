"""
AEPS biometric quality anomaly scorer.

Aadhaar Act §29 compliance boundary:
- Input: UIDAI-returned quality METADATA only (match score 0-100, attempt count,
  session duration, agent-level aggregates).
- Forbidden: fingerprint templates, iris templates, face images, raw biometric data.
- _assert_aadhaar_compliance() raises ValueError on any forbidden field — hard stop.

Separate from autoencoder.py to make the compliance boundary immediately visible to
auditors without reading through generic autoencoder code.
"""
from __future__ import annotations

from pathlib import Path

from fraud_detection.src.models.autoencoder import (
    AEPS_AE_FEATURES,
    AutoencoderScorer,
    build_aeps_autoencoder,
)

_FORBIDDEN_RAW_BIOMETRIC: frozenset[str] = frozenset([
    "fingerprint_template",
    "iris_template",
    "face_image",
    "biometric_raw",
    "aadhaar_biometric",
])


def _assert_aadhaar_compliance(features: dict) -> None:
    """Raise ValueError on any raw biometric field — Aadhaar Act §29."""
    violations = _FORBIDDEN_RAW_BIOMETRIC & features.keys()
    if violations:
        raise ValueError(
            f"Aadhaar Act §29 violation — raw biometric fields forbidden: {sorted(violations)}"
        )


class AepsAutoencoderScorer(AutoencoderScorer):
    """
    AEPS biometric quality anomaly scorer.

    Use score_session() instead of the base class score_single() — it runs
    the §29 compliance guard before passing features to the model.
    """

    def score_session(self, aeps_features: dict[str, float]) -> float:
        """Score AEPS session after verifying no raw biometric fields present."""
        _assert_aadhaar_compliance(aeps_features)
        return self.score_single(aeps_features)

    @classmethod
    def build(cls) -> "AepsAutoencoderScorer":
        """Untrained scorer wired to AEPS_AE_FEATURES. Call .calibrate() after loading weights."""
        return cls(
            model=build_aeps_autoencoder(),
            feature_names=list(AEPS_AE_FEATURES),
        )

    @classmethod
    def load(cls, path: Path) -> "AepsAutoencoderScorer":
        base = AutoencoderScorer.load(path)
        instance = cls(model=base._model, feature_names=base.feature_names)
        instance._threshold = base._threshold
        return instance
