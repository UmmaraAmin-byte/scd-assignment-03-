"""View functions for the Assignment 2 screens. Each view only translates
HTTP to service calls; validation, rules and scoring live in other layers."""

from __future__ import annotations

import json
from datetime import date, datetime

from flask import Flask, abort, flash, redirect, render_template, request, session, url_for

from noshow_risk.rules.action_policy import Policy, PolicyError
from noshow_risk.service.review_service import PermissionDenied, save_review
from noshow_risk.validation.input_validator import InvalidInput, validate_booking_form
from noshow_risk.web.context import current_user, repos, requires, runtime


def index():
    return redirect(url_for("flowboard"))


def login():
    if request.method == "POST":
        user = repos().users.by_username(request.form.get("username", ""))
        if user is not None:
            session["user"] = user["username"]
            return redirect(request.args.get("next") or url_for("flowboard"))
        flash("Unknown user", "error")
    return render_template("login.html")


def logout():
    session.clear()
    return redirect(url_for("login"))


@requires("noshow_view")
def flowboard():
    today = runtime().settings.clinic_today()
    day = date.fromisoformat(request.args.get("date") or today.isoformat())
    facility = request.args.get("facility", type=int)
    rows = repos().appointments.day_board(day, facility)
    return render_template(
        "flowboard.html", rows=rows, day=day, facility=facility, facilities=repos().appointments.facilities()
    )


def _validated_booking(form: dict) -> dict:
    clean = validate_booking_form(form, runtime().settings.clinic_today())
    if not repos().appointments.patient_exists(clean["pid"]):
        raise InvalidInput("pid", "patient not found")
    if not repos().appointments.facility_exists(clean["facility_id"]):
        raise InvalidInput("facility_id", "facility not found")
    return clean


def _score_after_booking(pc_eid: int) -> str:
    """Booking is already saved; scoring can fail without undoing it."""
    try:
        result = runtime().scoring_service(repos().conn).score_appointment(pc_eid)
    except Exception:  # noqa: BLE001 - any scoring fault must leave the booking intact
        runtime().logger.exception("scoring_failed_after_booking", extra={"data": {"pc_eid": pc_eid}})
        return " Risk scoring failed; the appointment is saved."
    return f" Risk: {result.band.value} ({result.source.value})." if result else ""


@requires("noshow_view")
def book():
    facilities = repos().appointments.facilities()
    if request.method == "GET":
        return render_template("book.html", form={}, facilities=facilities)
    try:
        clean = _validated_booking(request.form.to_dict())
    except InvalidInput as exc:
        flash(f"Not saved - {exc.field}: {exc.message}", "error")
        return render_template("book.html", form=request.form, facilities=facilities), 400
    booked_at = datetime.combine(runtime().settings.clinic_today(), datetime.now().time())
    pc_eid = repos().appointments.insert_event(clean, booked_at, current_user()["id"])
    flash(f"Appointment {pc_eid} saved.{_score_after_booking(pc_eid)}", "ok")
    return redirect(url_for("flowboard", date=clean["event_date"].isoformat(), facility=clean["facility_id"]))


@requires("noshow_view")
def queue():
    only = request.args.get("filter") or None
    window = repos().policy.active().review_window_days
    rows = repos().scores.queue(runtime().settings.clinic_today(), window, only)
    return render_template("queue.html", rows=rows, only=only)


@requires("noshow_view")
def score_detail(score_id: int):
    r = repos()
    score = r.scores.get(score_id)
    if score is None:
        abort(404)
    if request.method == "POST":
        return _save_review(score_id)
    return render_template(
        "detail.html",
        s=score,
        reasons=r.scores.reasons(score_id),
        reviews=r.reviews.for_score(score_id),
        policy=r.policy.active(),
        actions=json.loads(score["action_plan_json"]),
        features=json.loads(score["features_json"]),
    )


def _save_review(score_id: int):
    try:
        save_review(repos(), current_user(), score_id, request.form.to_dict(), runtime().logger)
    except PermissionDenied:
        abort(403)
    except InvalidInput as exc:
        flash(f"Review not saved - {exc.message}", "error")
        return redirect(url_for("score_detail", score_id=score_id))
    flash("Review saved. The appointment itself was not changed.", "ok")
    return redirect(url_for("queue"))


@requires("noshow_act")
def rescore(pc_eid: int):
    result = runtime().scoring_service(repos().conn).score_appointment(pc_eid)
    if result is None:
        flash("This appointment cannot be scored (cancelled, past or invalid data).", "error")
        return redirect(url_for("flowboard"))
    flash(f"Re-scored: {result.band.value} ({result.source.value}).", "ok")
    return redirect(url_for("score_detail", score_id=result.score_id))


def _policy_from_form(form) -> Policy:
    current = repos().policy.active()
    return Policy(
        float(form["high_threshold"]),
        float(form["medium_threshold"]),
        float(form["review_margin"]),
        int(form["extra_reminder_hours"]),
        int(form["review_window_days"]),
        form["active_scorer"],
        current.rule_high_points,
        current.rule_medium_points,
    )


@requires("admin")
def settings_page():
    r = repos()
    if request.method == "POST":
        try:
            r.policy.save(_policy_from_form(request.form), current_user()["id"])
            flash("Settings saved.", "ok")
        except (KeyError, ValueError, PolicyError) as exc:
            flash(f"Settings not saved - {exc}", "error")
        return redirect(url_for("settings_page"))
    rt = runtime()
    return render_template(
        "settings.html",
        policy=r.policy.active(),
        models=r.models.all(),
        stats=r.logs.summary(),
        pending=r.reviews.pending_count(),
        active=r.models.active(),
        scorer_name=rt.scorer.name if rt.scorer else "none",
        loads=json.loads,
    )


ROUTES = [  # (rule, endpoint, view, methods)
    ("/", "index", index, ["GET"]),
    ("/login", "login", login, ["GET", "POST"]),
    ("/logout", "logout", logout, ["GET"]),
    ("/flowboard", "flowboard", flowboard, ["GET"]),
    ("/book", "book", book, ["GET", "POST"]),
    ("/queue", "queue", queue, ["GET"]),
    ("/score/<int:score_id>", "score_detail", score_detail, ["GET", "POST"]),
    ("/rescore/<int:pc_eid>", "rescore", rescore, ["POST"]),
    ("/settings", "settings_page", settings_page, ["GET", "POST"]),
]


def register(app: Flask) -> None:
    for rule, endpoint, view, methods in ROUTES:
        app.add_url_rule(rule, endpoint, view, methods=methods)
