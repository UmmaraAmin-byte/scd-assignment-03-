"""Configuration comes from the environment only (no secrets in code). REQ-18."""

import pytest

from noshow_risk.config import Settings, get_settings, load_dotenv


def test_settings_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("NOSHOW_SCORER", "rule")
    monkeypatch.setenv("NOSHOW_TIMEOUT_MS", "250")
    monkeypatch.setenv("NOSHOW_TODAY", "2016-06-02")
    monkeypatch.setenv("NOSHOW_HTTP_API_KEY", "abc")
    s = get_settings()
    assert s.scorer == "rule" and s.timeout_ms == 250 and str(s.today) == "2016-06-02"
    assert "abc" not in repr(s)  # the key is excluded from repr, so it cannot leak into logs or tracebacks


def test_invalid_scorer_is_rejected(monkeypatch):
    monkeypatch.setenv("NOSHOW_SCORER", "chatgpt")
    with pytest.raises(ValueError):
        get_settings()


def test_dotenv_does_not_override_real_environment(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text("# comment\nNOSHOW_X_TEST=from_file\nNOSHOW_Y_TEST=file\nbad line\n")
    monkeypatch.setenv("NOSHOW_Y_TEST", "real")
    monkeypatch.delenv("NOSHOW_X_TEST", raising=False)
    load_dotenv(env)
    import os

    assert os.environ["NOSHOW_X_TEST"] == "from_file" and os.environ["NOSHOW_Y_TEST"] == "real"
    monkeypatch.delenv("NOSHOW_X_TEST")


def test_clinic_today_defaults_to_real_date(tmp_path):
    s = Settings(db_path=tmp_path, model_dir=tmp_path, log_path=tmp_path)
    assert s.clinic_today() is not None
