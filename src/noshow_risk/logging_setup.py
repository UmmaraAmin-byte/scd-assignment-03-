"""Structured (JSON lines) logging with a redaction filter.

Every scoring attempt is logged with request id, appointment id, derived
input features, output, confidence band, latency and model version. Keys
that could identify a patient or expose a secret are removed before writing.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

REDACT_KEYS = frozenset(
    {
        "fname",
        "lname",
        "name",
        "phone",
        "phone_cell",
        "email",
        "dob",
        "DOB",
        "pid",
        "api_key",
        "password",
        "secret",
        "token",
        "authorization",
        "x-api-key",
    }
)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_KEY_RE = re.compile(r"(?i)(api[_-]?key|token|password)\s*[=:]\s*\S+")

LOGGER_NAME = "noshow_risk"


def redact(value):
    if isinstance(value, dict):
        return {k: ("[REDACTED]" if k in REDACT_KEYS else redact(v)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return _KEY_RE.sub(r"\1=[REDACTED]", _EMAIL_RE.sub("[EMAIL]", value))
    return value


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        payload.update(redact(getattr(record, "data", {})))
        return json.dumps(payload, default=str, sort_keys=True)


def get_logger(log_path: Path | None = None) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if log_path is not None and not any(getattr(h, "_noshow_path", None) == str(log_path) for h in logger.handlers):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler._noshow_path = str(log_path)  # type: ignore[attr-defined]
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = True
    return logger
