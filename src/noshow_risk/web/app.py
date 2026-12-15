"""Flask application factory for the Assignment 2 screens (Section 4), running on
the simulated OpenEMR data. Views are in views.py, request helpers in context.py.

Screens: Patient Flow Board (modified), Add Appointment (unchanged form,
simulated), Risk Review Queue (new), Risk Score Detail (new) and Risk
Settings and Monitoring (new, administrator).
"""

from __future__ import annotations

import secrets

from flask import Flask

from noshow_risk.ai.factory import public_reason
from noshow_risk.ai.interface import RiskScorer
from noshow_risk.config import Settings, get_settings
from noshow_risk.runtime import Runtime
from noshow_risk.service.review_service import permissions
from noshow_risk.web import views
from noshow_risk.web.context import close_repos, current_user, repos, runtime

ACTION_LABELS = {
    "confirmation_call": "Confirmation call",
    "extra_reminder": "Extra reminder",
    "standard_reminder": "Standard reminder only",
    "no_consent_for_extra_reminder": "No consent for an extra reminder",
}


def template_globals() -> dict:
    rt = runtime()
    policy = repos().policy.active()
    user = current_user()
    return {
        "user": user,
        "perms": permissions(user),
        "fallback": rt.scorer is None or policy.active_scorer == "rule",
        "fallback_reason": public_reason(rt.scorer_problem)
        if rt.scorer is None
        else "rule-only mode selected by an administrator",
        "today": rt.settings.clinic_today(),
        "action_labels": ACTION_LABELS,
    }


def create_app(settings: Settings | None = None, scorer: RiskScorer | None = None) -> Flask:
    settings = settings or get_settings()
    app = Flask(__name__)
    app.config["SECRET_KEY"] = settings.secret_key or secrets.token_hex(16)
    app.extensions["noshow_runtime"] = Runtime.create(settings, scorer)
    app.teardown_appcontext(close_repos)
    app.context_processor(template_globals)
    views.register(app)
    return app
