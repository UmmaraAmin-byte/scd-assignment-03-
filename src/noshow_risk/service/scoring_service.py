"""Scoring orchestration (Assignment 2, Figure 3.2, steps 4-5).

validate -> features -> second validation -> AI call with time limit ->
output validation -> deterministic policy -> store -> log.
Any failure on the AI side falls back to the points rule and marks the
result for human review. The booking itself is never blocked or changed.
"""

from __future__ import annotations

import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from datetime import date

from noshow_risk.ai.factory import public_reason
from noshow_risk.ai.interface import RiskScorer, ScorerError
from noshow_risk.data.repositories import ActiveModel, Repositories
from noshow_risk.domain import (
    FEATURE_SCHEMA_VERSION,
    AppointmentRecord,
    EventType,
    FeatureVector,
    ScoreResult,
    Source,
)
from noshow_risk.features.feature_builder import build_features
from noshow_risk.rules.action_policy import Policy, decide_model, decide_rule
from noshow_risk.rules.business_rules import data_ready, has_reminder_consent, scoring_eligibility
from noshow_risk.rules.rule_scorer import score_points
from noshow_risk.validation.input_validator import InvalidInput, validate_features
from noshow_risk.validation.output_validator import InvalidOutput, check_output


class ScoringService:
    def __init__(
        self,
        repos: Repositories,
        scorer: RiskScorer | None,
        today: date,
        timeout_ms: int,
        executor: ThreadPoolExecutor,
        logger: logging.Logger,
        scorer_problem: str | None = None,
    ):
        self.repos = repos
        self.scorer = scorer
        self.today = today
        self.timeout_s = timeout_ms / 1000
        self.executor = executor
        self.logger = logger
        self.scorer_problem = public_reason(scorer_problem)  # stored and shown: no paths or hosts (D-03)

    # ---------------------------------------------------------------- public
    def score_appointment(self, pc_eid: int) -> ScoreResult | None:
        request_id = uuid.uuid4().hex[:12]
        appt = self.repos.appointments.get_for_scoring(pc_eid)
        if appt is None:
            raise LookupError(f"appointment {pc_eid} not found")
        why_not = scoring_eligibility(appt, self.today)
        if why_not:
            self._log(request_id, pc_eid, EventType.SKIPPED_INELIGIBLE, None, error_code=why_not)
            return None

        features = build_features(appt, self.repos.appointments.history_counts(appt.pid, appt.booked_at.date()))
        try:
            validate_features(features)
        except InvalidInput as exc:
            self._log(
                request_id,
                pc_eid,
                EventType.INVALID_INPUT,
                None,
                error_code=f"invalid_{exc.field}",
                features=features.values,
            )
            return None

        policy = self.repos.policy.active()
        active = self.repos.models.active()
        if policy.active_scorer == "rule":
            return self._rule(
                request_id,
                appt,
                features,
                policy,
                EventType.FALLBACK_RULE,
                "rule-only mode selected by an administrator",
            )
        if self.scorer is None:
            return self._rule(
                request_id,
                appt,
                features,
                policy,
                EventType.FALLBACK_RULE,
                f"model not used ({self.scorer_problem})",
                error_code="no_scorer",
            )
        if active is None or not data_ready(active.row_count, active.noshow_count):
            return self._rule(
                request_id, appt, features, policy, EventType.SKIPPED_NO_DATA, "not enough data for the AI model"
            )
        return self._model(request_id, appt, features, policy, active)

    # --------------------------------------------------------------- helpers
    def _model(
        self, request_id: str, appt: AppointmentRecord, features: FeatureVector, policy: Policy, active: ActiveModel
    ) -> ScoreResult:
        started = time.perf_counter()
        future = self.executor.submit(self.scorer.score, features)
        try:
            output = future.result(timeout=self.timeout_s)
            check_output(output, appt.pc_eid, active.version_tag, FEATURE_SCHEMA_VERSION)
        except FuturesTimeout:
            future.cancel()
            return self._rule(
                request_id,
                appt,
                features,
                policy,
                EventType.TIMEOUT,
                f"model did not answer within {int(self.timeout_s * 1000)} ms",
                error_code="timeout",
                latency=self._ms(started),
            )
        except InvalidOutput as exc:
            return self._rule(
                request_id,
                appt,
                features,
                policy,
                EventType.INVALID_OUTPUT,
                "model output failed validation",
                error_code=exc.code,
                latency=self._ms(started),
            )
        except ScorerError as exc:
            return self._rule(
                request_id,
                appt,
                features,
                policy,
                EventType.ERROR,
                "model unavailable",
                error_code=exc.code,
                latency=self._ms(started),
            )
        except Exception as exc:  # noqa: BLE001 - any unexpected model fault must not break booking
            return self._rule(
                request_id,
                appt,
                features,
                policy,
                EventType.ERROR,
                "unexpected model error",
                error_code=type(exc).__name__,
                latency=self._ms(started),
            )
        latency = self._ms(started)
        decision = decide_model(policy, output.score, has_reminder_consent(appt))
        result = ScoreResult(
            pc_eid=appt.pc_eid,
            source=Source.MODEL,
            band=decision.band,
            needs_review=decision.needs_review,
            review_reason=decision.review_reason,
            score=round(output.score, 4),
            rule_points=None,
            model_version=output.model_version,
            reasons=output.reasons,
            actions=decision.actions,
            event_type=EventType.SCORED,
            latency_ms=latency,
            features=features.values,
        )
        result.score_id = self.repos.scores.save(result, appt.pid, active.id)
        self._log(request_id, appt.pc_eid, EventType.SCORED, result, model_version_id=active.id)
        return result

    def _rule(
        self,
        request_id: str,
        appt: AppointmentRecord,
        features: FeatureVector,
        policy: Policy,
        event: EventType,
        why: str,
        error_code: str | None = None,
        latency: float | None = None,
    ) -> ScoreResult:
        rule = score_points(features.values)
        decision = decide_rule(policy, rule.points, has_reminder_consent(appt), why)
        result = ScoreResult(
            pc_eid=appt.pc_eid,
            source=Source.RULE,
            band=decision.band,
            needs_review=True,
            review_reason=decision.review_reason,
            score=None,
            rule_points=rule.points,
            model_version=None,
            reasons=rule.reasons,
            actions=decision.actions,
            event_type=event,
            latency_ms=latency or 0.0,
            features=features.values,
        )
        result.score_id = self.repos.scores.save(result, appt.pid, None)
        self._log(request_id, appt.pc_eid, event, result, error_code=error_code)
        return result

    @staticmethod
    def _ms(started: float) -> float:
        return round((time.perf_counter() - started) * 1000, 2)

    def _log(
        self,
        request_id: str,
        pc_eid: int,
        event: EventType,
        result: ScoreResult | None,
        error_code: str | None = None,
        model_version_id: int | None = None,
        features: dict | None = None,
    ) -> None:
        latency = result.latency_ms if result else None
        self.repos.logs.add(
            pc_eid, event.value, latency, result.score_id if result else None, model_version_id, error_code
        )
        data = {"request_id": request_id, "pc_eid": pc_eid, "event_type": event.value, "error_code": error_code}
        if result is not None:
            data.update(
                {
                    "source": result.source.value,
                    "score": result.score,
                    "rule_points": result.rule_points,
                    "band": result.band.value,
                    "needs_review": result.needs_review,
                    "model_version": result.model_version,
                    "latency_ms": result.latency_ms,
                    "features": result.features,
                    "score_id": result.score_id,
                }
            )
        elif features is not None:
            data["features"] = features
        self.logger.info("scoring", extra={"data": data})
