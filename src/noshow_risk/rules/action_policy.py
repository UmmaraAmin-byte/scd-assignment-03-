"""Deterministic policy: turns a score (or rule points) into a band and actions.

Thresholds live in noshow_policy_config so an administrator can change them
without a code change. The AI never chooses the band or the action itself.
"""

from __future__ import annotations

from dataclasses import dataclass

from noshow_risk.domain import Band, Decision, Source


class PolicyError(ValueError):
    pass


@dataclass(frozen=True)
class Policy:
    high_threshold: float = 0.35
    medium_threshold: float = 0.20
    review_margin: float = 0.01
    extra_reminder_hours: int = 24
    review_window_days: int = 7
    active_scorer: str = "model"
    rule_high_points: int = 5
    rule_medium_points: int = 3

    def validate(self) -> None:
        if not 0 < self.medium_threshold < self.high_threshold < 1:
            raise PolicyError("thresholds must satisfy 0 < Medium < High < 1")
        if not 0 <= self.review_margin <= 0.2:
            raise PolicyError("review margin must be between 0 and 0.2")
        if not 1 <= self.extra_reminder_hours <= 168:
            raise PolicyError("extra reminder hours must be between 1 and 168")
        if not 1 <= self.review_window_days <= 60:
            raise PolicyError("review window must be between 1 and 60 days")
        if self.active_scorer not in ("model", "rule"):
            raise PolicyError("active scorer must be 'model' or 'rule'")
        if not 0 < self.rule_medium_points < self.rule_high_points:
            raise PolicyError("rule points must satisfy 0 < Medium < High")


def _actions(band: Band, has_consent: bool) -> tuple[str, ...]:
    if band is Band.HIGH:
        actions = ["confirmation_call", "extra_reminder"]
    elif band is Band.MEDIUM:
        actions = ["extra_reminder"]
    else:
        return ("standard_reminder",)
    if not has_consent:
        actions = [a for a in actions if a != "extra_reminder"] + ["no_consent_for_extra_reminder"]
    return tuple(actions)


def decide_model(policy: Policy, score: float, has_consent: bool) -> Decision:
    if score >= policy.high_threshold:
        band = Band.HIGH
    elif score >= policy.medium_threshold:
        band = Band.MEDIUM
    else:
        band = Band.LOW
    # Review only where the call decision is uncertain: near the High threshold. The Medium/Low boundary
    # only decides an automatic extra reminder (changed after evaluation, see report Section 7).
    near_high = abs(score - policy.high_threshold) < policy.review_margin
    reason = f"Score is within {policy.review_margin:.3f} of the High threshold" if near_high else None
    return Decision(band=band, needs_review=near_high, review_reason=reason, actions=_actions(band, has_consent))


def decide_rule(policy: Policy, points: int, has_consent: bool, why: str) -> Decision:
    if points >= policy.rule_high_points:
        band = Band.HIGH
    elif points >= policy.rule_medium_points:
        band = Band.MEDIUM
    else:
        band = Band.LOW
    return Decision(band=band, needs_review=True, review_reason=f"Rule-based result: {why}",
                    actions=_actions(band, has_consent))


def decide(policy: Policy, source: Source, value: float, has_consent: bool, why: str = "") -> Decision:
    if source is Source.MODEL:
        return decide_model(policy, value, has_consent)
    return decide_rule(policy, int(value), has_consent, why)
