"""Configurable fake scorer for tests and failure injection (provider 'mock')."""

from __future__ import annotations

import time
from collections.abc import Callable

from noshow_risk.ai.interface import RiskScorer, ScorerError
from noshow_risk.domain import FEATURE_SCHEMA_VERSION, FeatureVector, Reason, ScorerOutput


class MockScorer(RiskScorer):
    name = "mock"

    def __init__(
        self,
        score: float = 0.5,
        version: str = "mock-1",
        delay_s: float = 0.0,
        error: ScorerError | None = None,
        output_factory: Callable[[FeatureVector], ScorerOutput] | None = None,
    ):
        self.fixed_score = score
        self.version = version
        self.delay_s = delay_s
        self.error = error
        self.output_factory = output_factory
        self.calls = 0

    @property
    def model_version(self) -> str:
        return self.version

    def score(self, features: FeatureVector) -> ScorerOutput:
        self.calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        if self.output_factory is not None:
            return self.output_factory(features)
        return ScorerOutput(
            pc_eid=features.pc_eid,
            score=self.fixed_score,
            model_version=self.version,
            feature_schema_version=FEATURE_SCHEMA_VERSION,
            reasons=(Reason("mock", "Mock reason", "raises"),),
        )
