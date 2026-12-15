"""Group I: evaluation harness, plus online/offline feature parity. REQ-05, REQ-20."""

import json
import random

import numpy as np
import pytest

from noshow_risk.data.db import connect
from noshow_risk.data.repositories import Repositories
from noshow_risk.domain import FEATURE_NAMES
from noshow_risk.features.feature_builder import build_features
from tests.conftest import ROOT, SIM_DB, needs_data, needs_sim_db


@pytest.fixture(scope="module")
def loaded():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from common import load_all, split_masks

    frame, feat, valid = load_all()
    return frame, feat, valid, {k: v & valid for k, v in split_masks(frame).items()}


@needs_data
def test_tc38_baseline_and_ai_on_the_same_test_set(loaded, tmp_path):
    from noshow_risk.evaluation import EXTRA, temporal_evaluation
    from noshow_risk.rules.action_policy import Policy

    frame, feat, _, masks = loaded
    feat = feat.copy()
    for col in EXTRA:
        feat[col] = frame[col]
    result = temporal_evaluation(feat, frame["label"], masks, seed=0, policy=Policy(0.30, 0.25, 0.02))
    n_test = int(masks["test"].sum())
    for name, scores in result["scores"].items():
        assert len(scores) == n_test and np.isfinite(scores).all(), name
    for name in ("uniform", "rule", "gbt"):
        assert {"recall_at_20", "precision_at_20", "roc_auc", "pr_auc"} <= set(result["metrics"][name])
    out = tmp_path / "metrics.json"
    out.write_text(json.dumps(result["metrics"], default=float))
    assert out.stat().st_size > 0
    loaded_metrics = json.loads(out.read_text())
    assert loaded_metrics["gbt"]["recall_at_20"] > loaded_metrics["rule"]["recall_at_20"]


@needs_data
def test_tc39_evaluation_is_reproducible(loaded):
    from noshow_risk.evaluation import EXTRA, temporal_evaluation
    from noshow_risk.rules.action_policy import Policy

    frame, feat, _, masks = loaded
    feat = feat.copy()
    for col in EXTRA:
        feat[col] = frame[col]
    a = temporal_evaluation(feat, frame["label"], masks, seed=3, policy=Policy(0.30, 0.25, 0.02))["metrics"]
    b = temporal_evaluation(feat, frame["label"], masks, seed=3, policy=Policy(0.30, 0.25, 0.02))["metrics"]
    assert json.dumps(a, sort_keys=True, default=float) == json.dumps(b, sort_keys=True, default=float)


@needs_data
@needs_sim_db
def test_tc40_online_features_match_offline_features(loaded):
    """The live FeatureBuilder (SQL) must give the training features (pandas) for the same appointment."""
    frame, feat, valid, _ = loaded
    repos = Repositories(connect(SIM_DB))
    rng = random.Random(0)
    in_db = valid & (frame["booked_at"].dt.normalize() <= "2016-06-01")  # the database holds bookings up to today
    rows = rng.sample(list(np.flatnonzero(in_db.to_numpy())), 2000)
    mismatches = []
    for i in rows:
        eid = int(frame.at[i, "pc_eid"])
        appt = repos.appointments.get_for_scoring(eid)
        online = build_features(appt, repos.appointments.history_counts(appt.pid, appt.booked_at.date())).values
        for name in FEATURE_NAMES:
            off = feat.at[i, name]
            on = online[name]
            same = (on is None and np.isnan(off)) or (on is not None and np.isclose(float(on), float(off)))
            if not same:
                mismatches.append((eid, name, on, off))
    repos.conn.close()
    assert mismatches == [], mismatches[:10]
