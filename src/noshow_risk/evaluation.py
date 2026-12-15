"""Full-scale evaluation harness (Assignment 3, Q4). Pure functions; the
script scripts/evaluate.py calls them and writes the result files."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from noshow_risk.rules.action_policy import Policy
from noshow_risk.training import (
    HGB_PARAMS,
    make_logreg,
    matrix,
    predict_bundle,
    probability_metrics,
    ranking_metrics,
    rule_points,
    top_k_mask,
    train_bundle,
)

EXTRA = ["scholarship", "hypertension", "diabetes", "alcoholism", "handicap"]


def uniform_scores(n: int, seed: int) -> np.ndarray:
    """Current system: every appointment is treated the same (random order)."""
    return np.random.default_rng(seed).random(n)


def band_metrics(y: np.ndarray, high_mask: np.ndarray) -> dict:
    caught = y[high_mask].sum()
    return {
        "flagged_share": float(high_mask.mean()),
        "recall": float(caught / max(y.sum(), 1)),
        "precision": float(y[high_mask].mean()) if high_mask.any() else float("nan"),
    }


def fit_extra_model(train_x: pd.DataFrame, train_y: pd.Series, cal_x: pd.DataFrame, cal_y: pd.Series, seed: int):
    """Ablation 'better data': same model plus five health/social flags from the dataset."""
    model = HistGradientBoostingClassifier(categorical_features=[3, 4], random_state=seed, **HGB_PARAMS)
    model.fit(np.column_stack([matrix(train_x), train_x[EXTRA].to_numpy()]), train_y)
    raw = model.predict_proba(np.column_stack([matrix(cal_x), cal_x[EXTRA].to_numpy()]))[:, 1]
    cal = IsotonicRegression(out_of_bounds="clip").fit(raw, cal_y)

    def predict(x: pd.DataFrame) -> np.ndarray:
        return cal.predict(model.predict_proba(np.column_stack([matrix(x), x[EXTRA].to_numpy()]))[:, 1])

    return predict


def fit_logreg(train_x: pd.DataFrame, train_y: pd.Series):
    model = make_logreg().fit(matrix(train_x, fill_rate=True), train_y)
    return lambda x: model.predict_proba(matrix(x, fill_rate=True))[:, 1]


def temporal_evaluation(feat: pd.DataFrame, y: pd.Series, masks: dict, seed: int, policy: Policy) -> dict:
    """Train on the past, calibrate on validation, test on the last 8 days."""
    tr, va, te = masks["train"], masks["val"], masks["test"]
    bundle = train_bundle(feat[tr], y[tr], feat[va], y[va], seed)
    yt = y[te].to_numpy()
    scores = {
        "uniform": uniform_scores(int(te.sum()), seed),
        "rule": rule_points(feat[te]).astype(float),
        "gbt": predict_bundle(bundle, feat[te]),
        "logreg": fit_logreg(feat[tr], y[tr])(feat[te]),
        "gbt_extra": fit_extra_model(feat[tr], y[tr], feat[va], y[va], seed)(feat[te]),
    }
    out = {name: ranking_metrics(yt, s, seed) for name, s in scores.items()}
    for name in ("gbt", "logreg", "gbt_extra"):
        out[name].update(probability_metrics(yt, scores[name]))
    out["bands"] = {
        "gbt_high": band_metrics(yt, scores["gbt"] >= policy.high_threshold),
        "rule_high": band_metrics(yt, scores["rule"] >= policy.rule_high_points),
        "gbt_needs_review_share": {
            str(margin): {
                "both_thresholds": float(
                    (
                        (np.abs(scores["gbt"] - policy.high_threshold) < margin)
                        | (np.abs(scores["gbt"] - policy.medium_threshold) < margin)
                    ).mean()
                ),
                "high_only": float((np.abs(scores["gbt"] - policy.high_threshold) < margin).mean()),
                "queue_share_high_only": float(
                    (
                        (scores["gbt"] >= policy.high_threshold)
                        | (np.abs(scores["gbt"] - policy.high_threshold) < margin)
                    ).mean()
                ),
            }
            for margin in (0.002, 0.005, 0.01, 0.02)
        },
    }
    return {"metrics": out, "scores": scores, "y": yt, "bundle": bundle}


def grouped_cv(feat: pd.DataFrame, y: pd.Series, groups: pd.Series, seed: int, folds: int = 5) -> dict:
    """Patient-grouped K-fold: every valid appointment is tested exactly once."""
    oof_gbt = np.zeros(len(y))
    rng = np.random.default_rng(seed)
    for train_idx, test_idx in GroupKFold(n_splits=folds).split(feat, y, groups):
        tr_groups = groups.iloc[train_idx].unique()
        cal_groups = set(rng.choice(tr_groups, size=int(0.15 * len(tr_groups)), replace=False))
        is_cal = groups.iloc[train_idx].isin(cal_groups).to_numpy()
        fit_idx, cal_idx = train_idx[~is_cal], train_idx[is_cal]
        bundle = train_bundle(feat.iloc[fit_idx], y.iloc[fit_idx], feat.iloc[cal_idx], y.iloc[cal_idx], seed)
        oof_gbt[test_idx] = predict_bundle(bundle, feat.iloc[test_idx])
    yv = y.to_numpy()
    scores = {"uniform": uniform_scores(len(yv), seed), "rule": rule_points(feat).astype(float), "gbt": oof_gbt}
    metrics = {name: ranking_metrics(yv, s, seed) for name, s in scores.items()}
    metrics["gbt"].update(probability_metrics(yv, oof_gbt))
    return {"metrics": metrics, "scores": scores, "y": yv}


def bootstrap_diff(y: np.ndarray, a: np.ndarray, b: np.ndarray, reps: int, seed: int) -> dict:
    """95% interval of recall@20(a) - recall@20(b) by resampling test cases."""
    rng = np.random.default_rng(seed)
    n = len(y)
    sel_a, sel_b = top_k_mask(a, 0.2, seed), top_k_mask(b, 0.2, seed)
    diffs = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        total = max(yy.sum(), 1)
        diffs.append((yy[sel_a[idx]].sum() - yy[sel_b[idx]].sum()) / total)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"mean": float(np.mean(diffs)), "ci95": [float(lo), float(hi)], "reps": reps}


def group_table(frame: pd.DataFrame, y: np.ndarray, scores: dict, seed: int) -> pd.DataFrame:
    """Recall of each group's no-shows under the global top-20% selection, plus AUC within the group."""
    selected = {name: top_k_mask(scores[name], 0.2, seed) for name in ("gbt", "rule")}
    rows = []
    for group_name, mask in group_masks(frame).items():
        m = mask.to_numpy()
        yy = y[m]
        row = {
            "group": group_name,
            "n": int(m.sum()),
            "no_shows": int(yy.sum()),
            "noshow_rate": float(yy.mean()) if m.any() else float("nan"),
        }
        for name in ("gbt", "rule"):
            row[f"recall20_{name}"] = float(yy[selected[name][m]].sum() / max(yy.sum(), 1))
            row[f"auc_{name}"] = float(roc_auc_score(yy, scores[name][m])) if 0 < yy.sum() < len(yy) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def group_masks(frame: pd.DataFrame) -> dict[str, pd.Series]:
    age, lead = frame["age"], frame["lead_days"]
    fac_size = frame["facility_rows_total"]
    return {
        "All": pd.Series(True, index=frame.index),
        "Age 0-12": age <= 12,
        "Age 13-30": age.between(13, 30),
        "Age 31-60": age.between(31, 60),
        "Age 61+": age >= 61,
        "Same-day booking": lead == 0,
        "Lead 1-7 days": lead.between(1, 7),
        "Lead 8-30 days": lead.between(8, 30),
        "Lead 31+ days": lead >= 31,
        "First recorded visit": frame["prior_appts"] == 0,
        "Returning patient": frame["prior_appts"] > 0,
        "Has missed before": frame["prior_noshows"] > 0,
        "Female": frame["sex_male"] == 0,
        "Male": frame["sex_male"] == 1,
        "Large facility (>=2000 appts)": fac_size >= 2000,
        "Rare facility (<300 appts)": fac_size < 300,
    }
