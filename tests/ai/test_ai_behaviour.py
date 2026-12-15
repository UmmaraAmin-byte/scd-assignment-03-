"""Group F: AI-specific tests on the real trained model. REQ-07, REQ-15, REQ-16.

Results of the sensitivity test are written to reports/ai_tests.json so the
report quotes measured numbers."""

import json

import numpy as np
import pytest

from noshow_risk.ai.mock_scorer import MockScorer
from noshow_risk.domain import Band, EventType, FeatureVector, Source
from tests.conftest import POLICY, ROOT, needs_data, needs_model, seed_db

REPORT = ROOT / "reports" / "ai_tests.json"


def _save(key: str, value) -> None:
    data = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    data[key] = value
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(data, indent=2))


@pytest.fixture(scope="module")
def test_rows():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from common import load_all, split_masks

    frame, feat, valid = load_all()
    te = split_masks(frame)["test"] & valid
    return feat[te].sample(500, random_state=0).reset_index(drop=True)


def _fv(row, eid=1) -> FeatureVector:
    values = {
        k: (None if isinstance(v, float) and np.isnan(v) else (int(v) if k != "prior_noshow_rate" else v))
        for k, v in row.items()
    }
    return FeatureVector(eid, values)


@needs_model
def test_tc26_consistency_across_repeated_runs(real_scorer):
    fv = FeatureVector(
        1,
        {
            "age": 25,
            "sex_male": 1,
            "lead_days": 20,
            "weekday": 1,
            "facility_id": 39,
            "prior_appts": 3,
            "prior_noshows": 1,
            "prior_noshow_rate": 1 / 3,
        },
    )
    outputs = {(o.score, o.reasons) for o in (real_scorer.score(fv) for _ in range(10))}
    _save("tc26_distinct_outputs_in_10_runs", len(outputs))
    assert len(outputs) == 1


@needs_model
@needs_data
def test_tc27_sensitivity_to_small_changes(real_scorer, test_rows):
    deltas, flips = [], 0
    for _, row in test_rows.iterrows():
        base = real_scorer.score(_fv(row)).score
        for field, step in (("age", 1), ("lead_days", 1)):
            changed = row.copy()
            changed[field] = max(0, changed[field] + step)
            new = real_scorer.score(_fv(changed)).score
            deltas.append(abs(new - base))
            flips += (base >= POLICY.high_threshold) != (new >= POLICY.high_threshold)
    deltas = np.array(deltas)
    summary = {
        "cases": int(len(deltas)),
        "median_abs_change": float(np.median(deltas)),
        "p95_abs_change": float(np.percentile(deltas, 95)),
        "max_abs_change": float(deltas.max()),
        "high_band_flips": int(flips),
        "high_band_flip_rate": float(flips / len(deltas)),
    }
    _save("tc27_sensitivity", summary)
    assert summary["median_abs_change"] <= 0.02 and summary["high_band_flip_rate"] <= 0.10


@needs_model
def test_tc28_boundary_and_rare_inputs(real_scorer):
    cases = {
        "newborn": {"age": 0, "lead_days": 0},
        "age_120": {"age": 120, "lead_days": 1},
        "lead_365": {"age": 40, "lead_days": 365},
        "unseen_facility": {"age": 40, "lead_days": 5, "facility_id": 999},
        "frequent_visitor": {
            "age": 40,
            "lead_days": 0,
            "prior_appts": 83,
            "prior_noshows": 15,
            "prior_noshow_rate": 15 / 83,
        },
        "saturday": {"age": 40, "lead_days": 3, "weekday": 5},
    }
    base = {
        "sex_male": 0,
        "weekday": 2,
        "facility_id": 39,
        "prior_appts": 0,
        "prior_noshows": 0,
        "prior_noshow_rate": None,
    }
    scores = {}
    for name, values in cases.items():
        out = real_scorer.score(FeatureVector(1, {**base, **values}))
        assert 0.0 <= out.score <= 1.0
        scores[name] = round(out.score, 4)
    _save("tc28_boundary_scores", scores)


def test_tc29_score_exactly_at_threshold(make_service, repos):
    results = [make_service(MockScorer(score=POLICY.high_threshold)).score_appointment(201) for _ in range(10)]
    assert {(r.band, r.needs_review) for r in results} == {(Band.HIGH, True)}


def test_tc30_not_enough_data(tmp_path, executor, logger, client_factory):
    from noshow_risk.service.scoring_service import ScoringService
    from tests.conftest import TODAY

    repos = seed_db(tmp_path / "small.sqlite", row_count=1200, noshow_count=150)
    mock = MockScorer()
    result = ScoringService(repos, mock, TODAY, 300, executor, logger).score_appointment(201)
    repos.conn.close()
    assert result.source is Source.RULE and result.event_type is EventType.SKIPPED_NO_DATA and mock.calls == 0
    client = client_factory(user="admin", register_model=False)
    page = client.get("/settings").get_data(as_text=True)
    assert "Not enough data to train the model" in page
    empty = client.get("/queue").get_data(as_text=True)
    assert "No appointments need a call" in empty
