"""Request-scoped helpers shared by the views: repositories, current user,
runtime and the permission decorator (replaces seven copies of the same
check that were inlined in create_app before the refactoring)."""

from __future__ import annotations

from functools import wraps

from flask import abort, current_app, g, redirect, request, url_for

from noshow_risk.data.db import connect
from noshow_risk.data.repositories import Repositories
from noshow_risk.runtime import Runtime
from noshow_risk.service.review_service import PermissionDenied, require


def runtime() -> Runtime:
    return current_app.extensions["noshow_runtime"]


def repos() -> Repositories:
    if "repos" not in g:
        g.repos = Repositories(connect(runtime().settings.db_path))
    return g.repos


def close_repos(_exc=None) -> None:
    r = g.pop("repos", None)
    if r is not None:
        r.conn.close()


def current_user():
    from flask import session

    name = session.get("user")
    return repos().users.by_username(name) if name else None


def requires(permission: str):
    """Redirect anonymous users to login; answer 403 (and log it) without the permission."""

    def decorator(view):
        @wraps(view)
        def wrapper(*args, **kwargs):
            user = current_user()
            if user is None:
                return redirect(url_for("login", next=request.path))
            try:
                require(user, permission, runtime().logger, request.path)
            except PermissionDenied:
                abort(403)
            return view(*args, **kwargs)

        return wrapper

    return decorator
