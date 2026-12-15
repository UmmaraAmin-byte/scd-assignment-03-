"""Group B (unit part): deterministic business rules and policy. REQ-03, REQ-07, REQ-16."""

from datetime import date, datetime

import pytest

from noshow_risk.domain import AppointmentRecord, Band
from noshow_risk.rules.action_policy import Policy, PolicyError, decide_model, decide_rule
from noshow_risk.rules.business_rules import data_ready, has_reminder_consent, scoring_eligibility
from noshow_risk.rules.rule_scorer import score_points

POLICY = Policy(high_threshold=0.30, medium_threshold=0.25, review_margin=0.02)


@pytest.mark.parametrize(
    "values,points",
    [
        ({"age": 70, "lead_days": 0, "prior_noshows": 0}, 0),
        ({"age": 25, "lead_days": 0, "prior_noshows": 0}, 1),
        ({"age": 40, "lead_days": 7, "prior_noshows": 0}, 1),
        ({"age": 40, "lead_days": 8, "prior_noshows": 0}, 2),
        ({"age": 40, "lead_days": 31, "prior_noshows": 1}, 6),
        ({"age": 21, "lead_days": 35, "prior_noshows": 2}, 8),
    ],
)
def test_rule_points_exact(values, points):
    assert score_points(values).points == points


def test_tc06_rules_same_output_for_same_input():
    values = {"age": 21, "lead_days": 35, "prior_noshows": 1}
    results = {score_points(values) for _ in range(10)}
    decisions = {decide_rule(POLICY, 7, True, "x") for _ in range(10)}
    assert len(results) == 1 and len(decisions) == 1
    assert next(iter(results)).points == 7 and next(iter(decisions)).band is Band.HIGH


def test_rule_reasons_at_most_three():
    result = score_points({"age": 21, "lead_days": 35, "prior_noshows": 2})
    assert len(result.reasons) == 3 and result.reasons[0].code == "rule_prior_noshow"


@pytest.mark.parametrize(
    "score,band,review",
    [
        (0.10, Band.LOW, False),
        (0.24, Band.LOW, False),
        (0.29, Band.MEDIUM, True),
        (0.27, Band.MEDIUM, False),
        (0.30, Band.HIGH, True),
        (0.45, Band.HIGH, False),
    ],
)
def test_policy_bands_and_review_margin(score, band, review):
    decision = decide_model(POLICY, score, has_consent=True)
    assert decision.band is band and decision.needs_review is review


def test_policy_actions_respect_consent():
    assert decide_model(POLICY, 0.5, True).actions == ("confirmation_call", "extra_reminder")
    assert "extra_reminder" not in decide_model(POLICY, 0.5, False).actions
    assert decide_model(POLICY, 0.1, False).actions == ("standard_reminder",)


def test_rule_results_always_need_review():
    assert decide_rule(POLICY, 0, True, "model off").needs_review is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"high_threshold": 0.2, "medium_threshold": 0.3},
        {"high_threshold": 1.2},
        {"review_margin": 0.5},
        {"extra_reminder_hours": 0},
        {"active_scorer": "gpt"},
    ],
)
def test_policy_validation(kwargs):
    with pytest.raises(PolicyError):
        Policy(**kwargs).validate()


def _appt(**kw):
    base = dict(
        pc_eid=1,
        pid=1,
        event_date=date(2016, 6, 3),
        booked_at=datetime(2016, 5, 1),
        facility_id=1,
        status="-",
        sex="Female",
        dob=date(1990, 1, 1),
        allow_sms=True,
        allow_email=False,
    )
    return AppointmentRecord(**{**base, **kw})


def test_eligibility_rules():
    today = date(2016, 6, 1)
    assert scoring_eligibility(_appt(), today) is None
    assert scoring_eligibility(_appt(status="x"), today) == "appointment is cancelled"
    assert scoring_eligibility(_appt(event_date=date(2016, 5, 31)), today) == "appointment date is in the past"
    assert scoring_eligibility(_appt(pid=0), today) == "no patient attached"
    late = _appt(booked_at=datetime(2016, 6, 2))
    assert scoring_eligibility(late, today) == "booking time is after the clinic date"
    assert has_reminder_consent(_appt(allow_sms=False)) is False


def test_minimum_data_rule():
    assert data_ready(5000, 500) and not data_ready(4999, 900) and not data_ready(9000, 499)
