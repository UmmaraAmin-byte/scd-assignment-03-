"""The interface every AI scorer implements.

Business modules depend only on this file. A new model or provider is added
by writing another class that implements ``RiskScorer`` and registering it in
``ai/factory.py``; no business module changes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from noshow_risk.domain import FeatureVector, ScorerOutput


class ScorerError(Exception):
    """Any failure inside an AI scorer. The service falls back to the rule."""

    code = "scorer_error"


class ScorerUnavailable(ScorerError):
    code = "unavailable"


class ScorerAuthError(ScorerError):
    code = "auth_failed"


class ModelIntegrityError(ScorerError):
    code = "integrity"


class PrivacyBlocked(ScorerError):
    code = "privacy_blocked"


class MalformedResponse(ScorerError):
    code = "malformed_response"


class RiskScorer(ABC):
    """Estimates the probability that an appointment will be missed."""

    name: str = "abstract"

    @property
    @abstractmethod
    def model_version(self) -> str:
        """Version tag of the model that produces scores (matches noshow_model_version)."""

    @abstractmethod
    def score(self, features: FeatureVector) -> ScorerOutput:
        """Return a probability in [0, 1] and up to three reasons.

        Implementations raise ``ScorerError`` (or a subclass) on failure and
        must never modify appointment data.
        """

    def is_ready(self) -> bool:  # pragma: no cover - overridden where needed
        return True
