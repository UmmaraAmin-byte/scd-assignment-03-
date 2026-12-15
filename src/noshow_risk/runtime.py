"""Composition root: wires settings, scorer, logger and services together.

This is the only place that knows which concrete scorer is used, so the
provider can be swapped without touching business modules.
"""

from __future__ import annotations

import logging
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from noshow_risk.ai.factory import build_scorer
from noshow_risk.ai.interface import RiskScorer
from noshow_risk.config import Settings
from noshow_risk.data.repositories import Repositories
from noshow_risk.logging_setup import get_logger
from noshow_risk.service.scoring_service import ScoringService


@dataclass
class Runtime:
    settings: Settings
    scorer: RiskScorer | None
    scorer_problem: str | None
    executor: ThreadPoolExecutor
    logger: logging.Logger

    @classmethod
    def create(cls, settings: Settings, scorer: RiskScorer | None = None) -> Runtime:
        problem = None
        if scorer is None:
            scorer, problem = build_scorer(settings)
        logger = get_logger(settings.log_path)
        if problem:
            logger.warning("scorer_unavailable", extra={"data": {"problem": problem}})
        return cls(settings, scorer, problem, ThreadPoolExecutor(max_workers=4, thread_name_prefix="scorer"), logger)

    def scoring_service(self, conn: sqlite3.Connection) -> ScoringService:
        return ScoringService(
            Repositories(conn),
            self.scorer,
            self.settings.clinic_today(),
            self.settings.timeout_ms,
            self.executor,
            self.logger,
            self.scorer_problem,
        )
