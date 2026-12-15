"""Human review of AI results (Risk Score Detail screen).

A review is stored as feedback; it never changes the appointment itself.
"""

from __future__ import annotations

import logging
import sqlite3

from noshow_risk.data.repositories import Repositories
from noshow_risk.validation.input_validator import InvalidInput, sanitize_text

DECISIONS = ("accept", "edit", "reject")
BANDS = ("low", "medium", "high")
CALL_OUTCOMES = ("called_confirmed", "called_rescheduled", "called_no_answer", "not_called")
FEEDBACK = ("about_right", "too_high", "too_low")


class PermissionDenied(Exception):
    pass


def permissions(user: sqlite3.Row | None) -> set[str]:
    if user is None:
        return set()
    return {p.strip() for p in (user["acl"] or "").split(",") if p.strip()}


def require(user: sqlite3.Row | None, permission: str, logger: logging.Logger, what: str) -> None:
    """Simulates AclMain::aclCheckCore('patients', 'noshow_risk', ...)."""
    if permission not in permissions(user):
        logger.warning(
            "access_denied",
            extra={"data": {"user": user["username"] if user else None, "permission": permission, "target": what}},
        )
        raise PermissionDenied(f"permission '{permission}' required")


def validate_review(form: dict, current_band: str) -> dict:
    decision = form.get("decision", "")
    if decision not in DECISIONS:
        raise InvalidInput("decision", "choose Accept, Change band or Dismiss flag")
    band = form.get("band_override") or None
    if decision == "edit":
        if band not in BANDS:
            raise InvalidInput("band_override", "a new band is required when changing the band")
        if band == current_band:
            raise InvalidInput("band_override", "the new band must differ from the current band")
    else:
        band = None
    outcome = form.get("call_outcome", "")
    if outcome not in CALL_OUTCOMES:
        raise InvalidInput("call_outcome", "a call outcome is required")
    feedback = form.get("feedback") or None
    if feedback is not None and feedback not in FEEDBACK:
        raise InvalidInput("feedback", "unknown feedback value")
    comment = sanitize_text(str(form.get("comment", "")), "comment", 1000)
    if decision in ("edit", "reject") and not comment:
        raise InvalidInput("comment", "a comment is required when changing or dismissing")
    return {
        "decision": decision,
        "band_override": band,
        "call_outcome": outcome,
        "feedback": feedback,
        "comment": comment or None,
    }


def save_review(
    repos: Repositories, user: sqlite3.Row | None, score_id: int, form: dict, logger: logging.Logger
) -> int:
    require(user, "noshow_act", logger, f"review score {score_id}")
    score = repos.scores.get(score_id)
    if score is None:
        raise LookupError(f"score {score_id} not found")
    review = validate_review(form, score["band"])
    review_id = repos.reviews.save(score_id, user["id"], review)
    logger.info(
        "review_saved",
        extra={
            "data": {
                "score_id": score_id,
                "review_id": review_id,
                "reviewer_id": user["id"],
                "decision": review["decision"],
                "feedback": review["feedback"],
            }
        },
    )
    return review_id
