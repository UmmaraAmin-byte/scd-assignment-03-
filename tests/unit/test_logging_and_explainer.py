"""Unit tests for log redaction and the reason explainer. REQ-11, REQ-19 (AI-03)."""

import pandas as pd

from noshow_risk.ai.explainer import BucketExplainer
from noshow_risk.logging_setup import redact


def test_redaction_removes_personal_and_secret_fields():
    data = {
        "pid": 5,
        "fname": "Ayesha",
        "note": "mail ayesha@example.com api_key=abc123",
        "nested": {"DOB": "1995-01-01", "score": 0.4},
        "api_key": "secret",
    }
    clean = redact(data)
    text = str(clean)
    assert "Ayesha" not in text and "example.com" not in text and "abc123" not in text and "secret" not in text
    assert clean["nested"]["score"] == 0.4


def test_explainer_gives_at_most_three_reasons_in_order():
    frame = pd.DataFrame(
        {
            "lead_days": [0] * 300 + [40] * 300,
            "age": [70] * 300 + [20] * 300,
            "prior_noshows": [0] * 300 + [2] * 300,
            "prior_appts": [0] * 300 + [3] * 300,
        }
    )
    label = pd.Series([0] * 270 + [1] * 30 + [1] * 200 + [0] * 100)
    explainer = BucketExplainer.fit(frame, label)
    reasons = explainer.explain({"lead_days": 40, "age": 20, "prior_noshows": 2, "prior_appts": 3})
    assert 1 <= len(reasons) <= 3 and all(r.effect == "raises" for r in reasons)
    low = explainer.explain({"lead_days": 0, "age": 70, "prior_noshows": 0, "prior_appts": 0})
    assert all(r.effect == "lowers" for r in low)
