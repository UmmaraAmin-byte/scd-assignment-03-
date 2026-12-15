"""Flask screens from Assignment 2 (Section 4), running on the simulated OpenEMR data.

Screens: Patient Flow Board (modified), Add Appointment (unchanged form,
simulated), Risk Review Queue (new), Risk Score Detail (new) and Risk
Settings and Monitoring (new, administrator).
"""

from __future__ import annotations

import json
import secrets
from datetime import date, datetime

from flask import Flask, abort, flash, g, redirect, render_template, request, session, url_for

from noshow_risk.ai.interface import RiskScorer
from noshow_risk.config import Settings, get_settings
from noshow_risk.data.db import connect
from noshow_risk.data.repositories import Repositories
from noshow_risk.rules.action_policy import Policy, PolicyError
from noshow_risk.runtime import Runtime
from noshow_risk.service.review_service import PermissionDenied, permissions, require, save_review
from noshow_risk.validation.input_validator import InvalidInput, validate_booking_form

ACTION_LABELS = {
    "confirmation_call": "Confirmation call",
    "extra_reminder": "Extra reminder",
    "standard_reminder": "Standard reminder only",
    "no_consent_for_extra_reminder": "No consent for an extra reminder",
}


def create_app(settings: Settings | None = None, scorer: RiskScorer | None = None) -> Flask:
    settings = settings or get_settings()
    runtime = Runtime.create(settings, scorer)
    app = Flask(__name__)
    app.config["SECRET_KEY"] = settings.secret_key or secrets.token_hex(16)
    app.extensions["noshow_runtime"] = runtime

    def repos() -> Repositories:
        if "repos" not in g:
            g.repos = Repositories(connect(settings.db_path))
        return g.repos

    @app.teardown_appcontext
    def _close(_exc):
        r = g.pop("repos", None)
        if r is not None:
            r.conn.close()

    def current_user():
        name = session.get("user")
        return repos().users.by_username(name) if name else None

    def needs(permission: str, what: str):
        user = current_user()
        if user is None:
            return redirect(url_for("login", next=request.path))
        try:
            require(user, permission, runtime.logger, what)
        except PermissionDenied:
            abort(403)
        return None

    @app.context_processor
    def _globals():
        policy = repos().policy.active()
        fallback = runtime.scorer is None or policy.active_scorer == "rule"
        user = current_user()
        return {
            "user": user,
            "perms": permissions(user),
            "fallback": fallback,
            "fallback_reason": runtime.scorer_problem or "rule-only mode selected by an administrator",
            "today": settings.clinic_today(),
            "action_labels": ACTION_LABELS,
        }

    @app.route("/")
    def index():
        return redirect(url_for("flowboard"))

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            user = repos().users.by_username(request.form.get("username", ""))
            if user is None:
                flash("Unknown user", "error")
            else:
                session["user"] = user["username"]
                return redirect(request.args.get("next") or url_for("flowboard"))
        return render_template("login.html")

    @app.route("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.route("/flowboard")
    def flowboard():
        if (resp := needs("noshow_view", "flow board")) is not None:
            return resp
        day = date.fromisoformat(request.args.get("date") or settings.clinic_today().isoformat())
        facility = request.args.get("facility", type=int)
        rows = repos().appointments.day_board(day, facility)
        return render_template(
            "flowboard.html", rows=rows, day=day, facility=facility, facilities=repos().appointments.facilities()
        )

    @app.route("/book", methods=["GET", "POST"])
    def book():
        if (resp := needs("noshow_view", "add appointment")) is not None:
            return resp
        r = repos()
        if request.method == "POST":
            try:
                clean = validate_booking_form(request.form.to_dict(), settings.clinic_today())
                if not r.appointments.patient_exists(clean["pid"]):
                    raise InvalidInput("pid", "patient not found")
                if not r.appointments.facility_exists(clean["facility_id"]):
                    raise InvalidInput("facility_id", "facility not found")
            except InvalidInput as exc:
                flash(f"Not saved - {exc.field}: {exc.message}", "error")
                return render_template("book.html", form=request.form, facilities=r.appointments.facilities()), 400
            booked_at = datetime.combine(settings.clinic_today(), datetime.now().time())
            pc_eid = r.appointments.insert_event(clean, booked_at, current_user()["id"])
            # Booking is complete here. Scoring runs afterwards and can never undo it.
            try:
                result = runtime.scoring_service(r.conn).score_appointment(pc_eid)
                note = f" Risk: {result.band.value} ({result.source.value})." if result else ""
            except Exception:  # noqa: BLE001
                runtime.logger.exception("scoring_failed_after_booking", extra={"data": {"pc_eid": pc_eid}})
                note = " Risk scoring failed; the appointment is saved."
            flash(f"Appointment {pc_eid} saved.{note}", "ok")
            return redirect(url_for("flowboard", date=clean["event_date"].isoformat(), facility=clean["facility_id"]))
        return render_template("book.html", form={}, facilities=r.appointments.facilities())

    @app.route("/queue")
    def queue():
        if (resp := needs("noshow_view", "review queue")) is not None:
            return resp
        only = request.args.get("filter") or None
        policy = repos().policy.active()
        rows = repos().scores.queue(settings.clinic_today(), policy.review_window_days, only)
        return render_template("queue.html", rows=rows, only=only)

    @app.route("/score/<int:score_id>", methods=["GET", "POST"])
    def score_detail(score_id: int):
        if (resp := needs("noshow_view", f"score {score_id}")) is not None:
            return resp
        r = repos()
        score = r.scores.get(score_id)
        if score is None:
            abort(404)
        if request.method == "POST":
            try:
                save_review(r, current_user(), score_id, request.form.to_dict(), runtime.logger)
            except PermissionDenied:
                abort(403)
            except InvalidInput as exc:
                flash(f"Review not saved - {exc.message}", "error")
                return redirect(url_for("score_detail", score_id=score_id))
            flash("Review saved. The appointment itself was not changed.", "ok")
            return redirect(url_for("queue"))
        return render_template(
            "detail.html",
            s=score,
            reasons=r.scores.reasons(score_id),
            reviews=r.reviews.for_score(score_id),
            policy=r.policy.active(),
            actions=json.loads(score["action_plan_json"]),
            features=json.loads(score["features_json"]),
        )

    @app.route("/rescore/<int:pc_eid>", methods=["POST"])
    def rescore(pc_eid: int):
        if (resp := needs("noshow_act", f"rescore {pc_eid}")) is not None:
            return resp
        result = runtime.scoring_service(repos().conn).score_appointment(pc_eid)
        if result is None:
            flash("This appointment cannot be scored (cancelled, past or invalid data).", "error")
            return redirect(url_for("flowboard"))
        flash(f"Re-scored: {result.band.value} ({result.source.value}).", "ok")
        return redirect(url_for("score_detail", score_id=result.score_id))

    @app.route("/settings", methods=["GET", "POST"])
    def settings_page():
        if (resp := needs("admin", "risk settings")) is not None:
            return resp
        r = repos()
        if request.method == "POST":
            try:
                f = request.form
                policy = Policy(
                    float(f["high_threshold"]),
                    float(f["medium_threshold"]),
                    float(f["review_margin"]),
                    int(f["extra_reminder_hours"]),
                    int(f["review_window_days"]),
                    f["active_scorer"],
                )
                r.policy.save(policy, current_user()["id"])
                flash("Settings saved.", "ok")
            except (KeyError, ValueError, PolicyError) as exc:
                flash(f"Settings not saved - {exc}", "error")
            return redirect(url_for("settings_page"))
        active = r.models.active()
        return render_template(
            "settings.html",
            policy=r.policy.active(),
            models=r.models.all(),
            stats=r.logs.summary(),
            pending=r.reviews.pending_count(),
            active=active,
            scorer_name=runtime.scorer.name if runtime.scorer else "none",
            loads=json.loads,
        )

    return app
