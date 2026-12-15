"""Runtime configuration.

All settings come from environment variables (optionally loaded from a local
``.env`` file that is git-ignored). Nothing secret is stored in code or in the
repository; ``.env.example`` lists the variable names only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VALID_SCORERS = ("local", "http", "mock", "rule")


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE lines from a .env file without overriding real env vars."""
    env_path = path or PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    db_path: Path
    model_dir: Path
    log_path: Path
    scorer: str = "local"
    timeout_ms: int = 300
    http_url: str = "http://127.0.0.1:8765/score"
    http_api_key: str = field(default="", repr=False)  # never printed
    allow_external: bool = False
    today: date | None = None
    secret_key: str = field(default="", repr=False)

    def clinic_today(self) -> date:
        return self.today or date.today()


def get_settings() -> Settings:
    load_dotenv()
    scorer = os.environ.get("NOSHOW_SCORER", "local").strip().lower()
    if scorer not in VALID_SCORERS:
        raise ValueError(f"NOSHOW_SCORER must be one of {VALID_SCORERS}, got {scorer!r}")
    today_raw = os.environ.get("NOSHOW_TODAY", "").strip()
    return Settings(
        db_path=Path(os.environ.get("NOSHOW_DB_PATH", PROJECT_ROOT / "data" / "openemr_sim.sqlite")),
        model_dir=Path(os.environ.get("NOSHOW_MODEL_DIR", PROJECT_ROOT / "models" / "active")),
        log_path=Path(os.environ.get("NOSHOW_LOG_PATH", PROJECT_ROOT / "logs" / "scoring.jsonl")),
        scorer=scorer,
        timeout_ms=int(os.environ.get("NOSHOW_TIMEOUT_MS", "300")),
        http_url=os.environ.get("NOSHOW_HTTP_URL", "http://127.0.0.1:8765/score"),
        http_api_key=os.environ.get("NOSHOW_HTTP_API_KEY", ""),
        allow_external=_env_bool("NOSHOW_ALLOW_EXTERNAL", False),
        today=date.fromisoformat(today_raw) if today_raw else None,
        secret_key=os.environ.get("FLASK_SECRET_KEY", ""),
    )
