"""Chooses the AI provider from configuration (NOSHOW_SCORER)."""

from __future__ import annotations

from noshow_risk.ai.gbt_scorer import GradientBoostedScorer
from noshow_risk.ai.http_scorer import HttpModelScorer
from noshow_risk.ai.interface import RiskScorer, ScorerError
from noshow_risk.ai.mock_scorer import MockScorer
from noshow_risk.config import Settings


def build_scorer(settings: Settings) -> tuple[RiskScorer | None, str | None]:
    """Return (scorer, problem). scorer is None when the rule must be used."""
    try:
        if settings.scorer == "rule":
            return None, "rule-only scoring selected in configuration"
        if settings.scorer == "local":
            return GradientBoostedScorer(settings.model_dir), None
        if settings.scorer == "http":
            return HttpModelScorer(settings.http_url, settings.http_api_key,
                                   settings.timeout_ms / 1000, settings.allow_external), None
        if settings.scorer == "mock":
            return MockScorer(), None
    except ScorerError as exc:
        return None, f"{exc.code}: {exc}"
    return None, f"unknown scorer {settings.scorer!r}"
