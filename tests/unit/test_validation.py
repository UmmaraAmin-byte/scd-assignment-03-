"""Group A: input validation (deterministic unit tests). REQ-01, REQ-02."""

from datetime import date

import pytest

from noshow_risk.domain import FeatureVector
from noshow_risk.validation.input_validator import InvalidInput, validate_booking_form, validate_features

TODAY = date(2016, 6, 1)
VALID = {"pid": "5", "facility_id": "2", "event_date": "2016-06-03", "hour": "10", "minute": "30",
         "duration": "15", "title": "Office Visit", "comments": "Follow-up"}
GOOD_FEATURES = {"age": 30, "sex_male": 0, "lead_days": 5, "weekday": 2, "facility_id": 2,
                 "prior_appts": 2, "prior_noshows": 1, "prior_noshow_rate": 0.5}


def test_tc01_valid_input_is_accepted():
    clean = validate_booking_form(VALID, TODAY)
    assert clean["pid"] == 5 and clean["start_time"] == "10:30:00" and clean["event_date"] == date(2016, 6, 3)
    validate_features(FeatureVector(1, dict(GOOD_FEATURES)))  # does not raise


@pytest.mark.parametrize("field", ["pid", "facility_id", "event_date", "hour", "minute", "duration"])
def test_tc02_missing_required_field_is_rejected(field):
    form = {k: v for k, v in VALID.items() if k != field}
    with pytest.raises(InvalidInput) as exc:
        validate_booking_form(form, TODAY)
    assert exc.value.field == field and "required" in exc.value.message


def test_tc02_missing_feature_is_rejected():
    values = {k: v for k, v in GOOD_FEATURES.items() if k != "lead_days"}
    with pytest.raises(InvalidInput) as exc:
        validate_features(FeatureVector(1, values))
    assert exc.value.field == "lead_days"


@pytest.mark.parametrize("field,value", [("duration", "abc"), ("hour", "ten"), ("pid", "1.5")])
def test_tc03_wrong_data_type_is_rejected(field, value):
    with pytest.raises(InvalidInput) as exc:
        validate_booking_form({**VALID, field: value}, TODAY)
    assert exc.value.field == field and "whole number" in exc.value.message


def test_tc03_wrong_feature_type_is_rejected():
    with pytest.raises(InvalidInput):
        validate_features(FeatureVector(1, {**GOOD_FEATURES, "age": "thirty"}))
    with pytest.raises(InvalidInput):
        validate_features(FeatureVector(1, {**GOOD_FEATURES, "lead_days": True}))


@pytest.mark.parametrize("field,bad,good", [("hour", ["-1", "24"], ["0", "23"]),
                                            ("minute", ["-1", "60"], ["0", "59"]),
                                            ("duration", ["4", "481"], ["5", "480"])])
def test_tc04_out_of_range_rejected_boundaries_accepted(field, bad, good):
    for value in bad:
        with pytest.raises(InvalidInput):
            validate_booking_form({**VALID, field: value}, TODAY)
    for value in good:
        validate_booking_form({**VALID, field: value}, TODAY)


def test_tc04_feature_ranges():
    for field, bad in (("age", -1), ("age", 121), ("lead_days", -1), ("lead_days", 366), ("weekday", 7)):
        with pytest.raises(InvalidInput):
            validate_features(FeatureVector(1, {**GOOD_FEATURES, field: bad}))
    for field, ok in (("age", 0), ("age", 120), ("lead_days", 0), ("lead_days", 365)):
        validate_features(FeatureVector(1, {**GOOD_FEATURES, field: ok}))
    with pytest.raises(InvalidInput):
        validate_features(FeatureVector(1, {**GOOD_FEATURES, "prior_noshows": 3}))  # more than prior_appts


def test_tc04_past_date_rejected():
    with pytest.raises(InvalidInput) as exc:
        validate_booking_form({**VALID, "event_date": "2016-05-31"}, TODAY)
    assert exc.value.field == "event_date"


def test_tc05_unsafe_input_is_sanitised():
    clean = validate_booking_form({**VALID, "comments": "<script>alert(1)</script>Call\x00 back",
                                   "title": "<b>Visit</b>"}, TODAY)
    assert "<" not in clean["comments"] and "\x00" not in clean["comments"]
    assert clean["title"] == "Visit"


def test_tc05_oversized_input_is_rejected():
    with pytest.raises(InvalidInput) as exc:
        validate_booking_form({**VALID, "comments": "x" * 256}, TODAY)
    assert exc.value.field == "comments"
    validate_booking_form({**VALID, "comments": "x" * 255}, TODAY)
