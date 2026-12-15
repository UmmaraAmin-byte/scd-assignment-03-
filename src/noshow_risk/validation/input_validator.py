"""Input validation.

Layer 1: ``validate_booking_form`` mirrors the checks of the unchanged
Add/Edit Appointment form (validateform() in OpenEMR) and sanitises text.
Layer 2: ``validate_features`` runs inside the AI module just before the
model is called, so data that bypassed the form is still rejected.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime

from noshow_risk.domain import FEATURE_NAMES, FeatureVector

MAX_TITLE = 150
MAX_COMMENT = 255
_TAG_RE = re.compile(r"<[^>]*>")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class InvalidInput(ValueError):
    def __init__(self, field: str, message: str):
        super().__init__(f"{field}: {message}")
        self.field = field
        self.message = message


def sanitize_text(value: str, field: str, max_length: int) -> str:
    """Remove control characters and HTML tags; reject oversized text."""
    if len(value) > max_length:
        raise InvalidInput(field, f"must be at most {max_length} characters")
    cleaned = _TAG_RE.sub("", _CONTROL_RE.sub("", value)).strip()
    return cleaned


def _int(form: dict, field: str, low: int, high: int) -> int:
    raw = str(form.get(field, "")).strip()
    if raw == "":
        raise InvalidInput(field, "is required")
    try:
        value = int(raw)
    except ValueError:
        raise InvalidInput(field, "must be a whole number") from None
    if not low <= value <= high:
        raise InvalidInput(field, f"must be between {low} and {high}")
    return value


def validate_booking_form(form: dict, today: date) -> dict:
    """Validate the simulated Add/Edit Appointment form. Raises InvalidInput."""
    pid = _int(form, "pid", 1, 10**12)
    facility_id = _int(form, "facility_id", 1, 10**6)
    raw_date = str(form.get("event_date", "")).strip()
    if not raw_date:
        raise InvalidInput("event_date", "is required")
    try:
        event_date = date.fromisoformat(raw_date)
    except ValueError:
        raise InvalidInput("event_date", "must be a date in YYYY-MM-DD format") from None
    if event_date < today:
        raise InvalidInput("event_date", "cannot be in the past")
    hour = _int(form, "hour", 0, 23)
    minute = _int(form, "minute", 0, 59)
    duration = _int(form, "duration", 5, 480)
    return {
        "pid": pid,
        "facility_id": facility_id,
        "event_date": event_date,
        "start_time": f"{hour:02d}:{minute:02d}:00",
        "duration_min": duration,
        "title": sanitize_text(str(form.get("title", "Office Visit")), "title", MAX_TITLE) or "Office Visit",
        "comments": sanitize_text(str(form.get("comments", "")), "comments", MAX_COMMENT),
    }


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


RANGES = {
    "age": (0, 120),
    "sex_male": (0, 1),
    "lead_days": (0, 365),
    "weekday": (0, 6),
    "facility_id": (1, 10**6),
    "prior_appts": (0, 10_000),
    "prior_noshows": (0, 10_000),
}


def validate_features(fv: FeatureVector) -> None:
    """Second validation layer, run immediately before the AI call."""
    if not isinstance(fv.pc_eid, int) or fv.pc_eid <= 0:
        raise InvalidInput("pc_eid", "must be a positive integer")
    missing = [name for name in FEATURE_NAMES if name not in fv.values]
    if missing:
        raise InvalidInput(missing[0], "is missing")
    for name, (low, high) in RANGES.items():
        value = fv.values[name]
        if not _is_number(value):
            raise InvalidInput(name, "must be a number")
        if not low <= value <= high:
            raise InvalidInput(name, f"must be between {low} and {high}")
    if fv.values["prior_noshows"] > fv.values["prior_appts"]:
        raise InvalidInput("prior_noshows", "cannot exceed prior_appts")
    rate = fv.values["prior_noshow_rate"]
    if rate is not None and (not _is_number(rate) or not 0 <= rate <= 1):
        raise InvalidInput("prior_noshow_rate", "must be empty or between 0 and 1")


def parse_booked_at(value: str) -> datetime:
    return datetime.fromisoformat(value)
