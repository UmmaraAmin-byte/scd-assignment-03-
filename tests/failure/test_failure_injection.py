"""Group E: failure injection. Each fault is caused on purpose. REQ-01, REQ-03, REQ-13, REQ-14."""

import socket

from noshow_risk.ai.factory import build_scorer
from noshow_risk.ai.gbt_scorer import GradientBoostedScorer
from noshow_risk.ai.http_scorer import HttpModelScorer
from noshow_risk.ai.mock_scorer import MockScorer
from noshow_risk.ai.model_server import make_server, serve_in_thread
from noshow_risk.domain import FEATURE_SCHEMA_VERSION, EventType, ScorerOutput, Source
from tests.conftest import MODEL_DIR, app_settings, needs_model


def _closed_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_tc20_model_service_down(make_service, read_log, client_factory):
    url = f"http://127.0.0.1:{_closed_port()}/score"  # nothing listens here
    result = make_service(HttpModelScorer(url, "k", 0.3)).score_appointment(201)
    assert result.source is Source.RULE and result.needs_review
    assert read_log()[-1]["event_type"] == "error" and read_log()[-1]["error_code"] == "unavailable"


def test_tc20_model_file_missing_shows_banner(tmp_path, client_factory):
    settings = app_settings(tmp_path, "local", model_dir=tmp_path / "deleted")
    scorer, problem = build_scorer(settings)
    assert scorer is None and "model files missing" in problem
    client = client_factory(scorer="local", settings_kw={"model_dir": tmp_path / "deleted"})
    page = client.get("/flowboard?date=2016-06-05").get_data(as_text=True)
    assert "AI model not in use" in page and "model files or model service are unavailable" in page
    assert str(tmp_path) not in page  # D-03: no server paths on screen
    booked = client.post(
        "/book",
        data={"pid": "1", "facility_id": "1", "event_date": "2016-06-02", "hour": "9", "minute": "0", "duration": "15"},
        follow_redirects=True,
    )
    text = booked.get_data(as_text=True)
    assert "saved. Risk:" in text and "(rule)" in text
    detail = client.get("/score/1").get_data(as_text=True)
    assert "Rule-based result" in detail and str(tmp_path) not in detail  # stored review reason is safe too


def test_tc21_latency_limit_enforced(make_service, read_log):
    result = make_service(MockScorer(delay_s=2.0), timeout_ms=300).score_appointment(203)
    entry = read_log()[-1]
    assert result.source is Source.RULE and entry["event_type"] == "timeout"
    assert 290 <= entry["latency_ms"] < 600


def test_tc22_bad_data_bypassing_the_form_is_rejected_before_the_model(make_service, repos, read_log):
    mock = MockScorer()
    # Corrupt rows directly in the tables, bypassing the Add Appointment form.
    repos.conn.execute("UPDATE patient_data SET DOB = '2017-01-01' WHERE pid = 2")  # impossible age
    repos.conn.execute("UPDATE openemr_postcalendar_events SET pc_facility = NULL WHERE pc_eid = 203")
    repos.conn.commit()
    service = make_service(mock)
    assert service.score_appointment(202) is None and service.score_appointment(203) is None
    assert service.score_appointment(206) is None  # booked after the clinic date: rejected by the rule layer
    assert mock.calls == 0
    codes = [e["error_code"] for e in read_log() if e["event_type"] in ("invalid_input", "skipped_ineligible")]
    assert codes == ["invalid_age", "invalid_facility_id", "booking time is after the clinic date"]


def test_tc23_output_that_violates_a_rule_is_blocked(make_service, read_log):
    def other_appointment(fv):
        return ScorerOutput(fv.pc_eid + 1, 0.9, "mock-1", FEATURE_SCHEMA_VERSION)

    for factory, code in (
        (other_appointment, "wrong_appointment"),
        (lambda fv: ScorerOutput(fv.pc_eid, -0.2, "mock-1", FEATURE_SCHEMA_VERSION), "score_out_of_range"),
    ):
        result = make_service(MockScorer(output_factory=factory)).score_appointment(201)
        assert result.source is Source.RULE and result.needs_review and result.event_type is EventType.INVALID_OUTPUT
        assert read_log()[-1]["error_code"] == code


def test_tc24_sensitive_data_to_external_service_is_blocked(tmp_path, make_service, read_log):
    settings = app_settings(tmp_path, "http", http_url="https://api.example-ai.com/v1/score")
    scorer, problem = build_scorer(settings)
    assert scorer is None and problem.startswith("privacy_blocked")
    result = make_service(scorer, problem=problem).score_appointment(201)
    assert result.source is Source.RULE and read_log()[-1]["error_code"] == "no_scorer"


@needs_model
def test_tc25_invalid_credentials(make_service, read_log, tmp_path):
    server = make_server(GradientBoostedScorer(MODEL_DIR), api_key="correct-key-123")
    serve_in_thread(server)
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/score"
        result = make_service(HttpModelScorer(url, "WRONG-key-999", 1.0)).score_appointment(201)
        assert result.source is Source.RULE and read_log()[-1]["error_code"] == "auth_failed"
        log_text = (tmp_path / "scoring.jsonl").read_text()
        assert "WRONG-key-999" not in log_text and "correct-key-123" not in log_text
    finally:
        server.shutdown()
