"""Deterministic business rules that always stay outside the AI."""

from __future__ import annotations

from datetime import date

from noshow_risk.domain import CANCELLED_STATUSES, AppointmentRecord

MIN_LABELLED_APPOINTMENTS = 5000
MIN_NO_SHOWS = 500


def scoring_eligibility(appt: AppointmentRecord, today: date) -> str | None:
    """Return None if the appointment may be scored, else the reason it may not."""
    if not appt.pid:
        return "no patient attached"
    if appt.status in CANCELLED_STATUSES:
        return "appointment is cancelled"
    if appt.event_date < today:
        return "appointment date is in the past"
    if appt.booked_at.date() > today:
        return "booking time is after the clinic date"
    return None


def has_reminder_consent(appt: AppointmentRecord) -> bool:
    """Extra reminders need the same HIPAA consent flags as standard ones."""
    return appt.allow_sms or appt.allow_email


def data_ready(labelled: int, no_shows: int) -> bool:
    """Minimum-data rule from Assignment 1: train only with enough history."""
    return labelled >= MIN_LABELLED_APPOINTMENTS and no_shows >= MIN_NO_SHOWS
