"""The traditional, hand-written points rule (fallback scorer).

Deterministic: the same features always give the same points and band. It is
used when the model is switched off, unavailable, too slow, returns an
invalid output, or when there is not enough data to train a model.

Points
    previous no-shows   1 -> +3, 2 or more -> +4
    lead time (days)    1-7 -> +1, 8-30 -> +2, 31 or more -> +3
    age                 13-30 -> +1
Bands (defaults, stored in noshow_policy_config)
    5 or more -> High, 3-4 -> Medium, 0-2 -> Low
"""

from __future__ import annotations

from dataclasses import dataclass

from noshow_risk.domain import Reason

MAX_POINTS = 8


@dataclass(frozen=True)
class RuleResult:
    points: int
    reasons: tuple[Reason, ...]


def _lead_points(lead_days: int) -> int:
    if lead_days >= 31:
        return 3
    if lead_days >= 8:
        return 2
    if lead_days >= 1:
        return 1
    return 0


def score_points(values: dict) -> RuleResult:
    """Return rule points and the reasons that contributed (largest first)."""
    parts: list[tuple[int, Reason]] = []
    prior_noshows = int(values.get("prior_noshows") or 0)
    if prior_noshows:
        pts = 4 if prior_noshows >= 2 else 3
        plural = "s" if prior_noshows != 1 else ""
        text = f"Missed {prior_noshows} previous visit{plural} (+{pts})"
        parts.append((pts, Reason("rule_prior_noshow", text, "raises")))
    lead = int(values.get("lead_days") or 0)
    lead_pts = _lead_points(lead)
    if lead_pts:
        parts.append((lead_pts, Reason("rule_lead_time", f"Booked {lead} days ahead (+{lead_pts})", "raises")))
    age = values.get("age")
    if age is not None and 13 <= int(age) <= 30:
        parts.append((1, Reason("rule_age", f"Age {int(age)} is in the 13-30 group (+1)", "raises")))
    parts.sort(key=lambda p: p[0], reverse=True)
    return RuleResult(points=sum(p for p, _ in parts), reasons=tuple(r for _, r in parts[:3]))
