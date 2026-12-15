"""Plain data types shared by all layers. No behaviour, no I/O."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum

FEATURE_SCHEMA_VERSION = "1.0"

# Order matters: the model is trained on columns in exactly this order.
FEATURE_NAMES = (
    "age",
    "sex_male",
    "lead_days",
    "weekday",
    "facility_id",
    "prior_appts",
    "prior_noshows",
    "prior_noshow_rate",
)

# OpenEMR list 'apptstat' codes used by this workflow.
STATUS_NO_SHOW = "?"
STATUS_CHECKED_OUT = ">"
STATUS_NONE = "-"
CANCELLED_STATUSES = frozenset({"x", "%"})
ATTENDED_STATUSES = frozenset({">", "@", "~", "<", "$"})


class Band(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Source(str, Enum):
    MODEL = "model"
    RULE = "rule"


class EventType(str, Enum):
    SCORED = "scored"
    FALLBACK_RULE = "fallback_rule"
    TIMEOUT = "timeout"
    INVALID_OUTPUT = "invalid_output"
    INVALID_INPUT = "invalid_input"
    ERROR = "error"
    SKIPPED_NO_DATA = "skipped_no_data"
    SKIPPED_INELIGIBLE = "skipped_ineligible"


@dataclass(frozen=True)
class AppointmentRecord:
    """One row of openemr_postcalendar_events joined with patient_data."""

    pc_eid: int
    pid: int
    event_date: date
    booked_at: datetime
    facility_id: int
    status: str
    sex: str
    dob: date | None
    allow_sms: bool
    allow_email: bool


@dataclass(frozen=True)
class FeatureVector:
    pc_eid: int
    values: dict[str, float | int | None]
    schema_version: str = FEATURE_SCHEMA_VERSION

    def as_row(self) -> list[float]:
        return [float("nan") if self.values[n] is None else float(self.values[n]) for n in FEATURE_NAMES]


@dataclass(frozen=True)
class Reason:
    code: str
    text: str
    effect: str  # 'raises' | 'lowers'


@dataclass(frozen=True)
class ScorerOutput:
    """What an AI scorer returns. Checked by OutputValidator before use."""

    pc_eid: int
    score: float
    model_version: str
    feature_schema_version: str
    reasons: tuple[Reason, ...] = ()


@dataclass(frozen=True)
class Decision:
    band: Band
    needs_review: bool
    review_reason: str | None
    actions: tuple[str, ...]


@dataclass
class ScoreResult:
    """Final, stored result of one scoring attempt."""

    pc_eid: int
    source: Source
    band: Band
    needs_review: bool
    review_reason: str | None
    score: float | None
    rule_points: int | None
    model_version: str | None
    reasons: tuple[Reason, ...]
    actions: tuple[str, ...]
    event_type: EventType
    latency_ms: float
    score_id: int | None = None
    features: dict = field(default_factory=dict)
