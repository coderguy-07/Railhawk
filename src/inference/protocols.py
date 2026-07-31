"""
Model interface Protocols for dependency injection.

Using typing.Protocol (structural subtyping) instead of ABC so concrete model
classes need only match the interface — no inheritance required. runtime_checkable
enables isinstance() checks during model-load verification at startup.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class GBMPredictor(Protocol):
    feature_names: list[str]

    def predict(self, X: np.ndarray) -> np.ndarray: ...
    def explain(self, features: dict, top_n: int) -> list[dict]: ...


@runtime_checkable
class SequencePredictor(Protocol):
    def predict(self, sequence: np.ndarray) -> float: ...


@runtime_checkable
class AnomalyScorer(Protocol):
    def score_single(self, features: dict) -> float: ...
