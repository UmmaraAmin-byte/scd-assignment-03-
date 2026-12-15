"""Plain-language reasons for a score (requirement AI-03: at most three).

The explainer is fitted on the training data only. For each feature it stores
the no-show rate of each value bucket. A reason is produced when the
appointment's bucket differs from the overall rate; the largest differences
are reported first. This is a transparent approximation, not an exact
attribution of the gradient-boosted model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from noshow_risk.domain import Reason

# Bucket edges (right-open) for numeric features.
BUCKETS: dict[str, list[float]] = {
    "lead_days": [0, 1, 8, 31, 10_000],
    "age": [0, 13, 19, 31, 46, 61, 200],
    "prior_noshows": [0, 1, 2, 10_000],
    "prior_appts": [0, 1, 3, 10_000],
}

MIN_LIFT = 0.03  # ignore differences smaller than 3 percentage points
MIN_BUCKET_ROWS = 200


def _bucket(feature: str, value: float) -> int:
    edges = BUCKETS[feature]
    return int(np.searchsorted(edges, value, side="right") - 1)


def _text(feature: str, value: float) -> str:
    v = int(value)
    if feature == "lead_days":
        return "Booked on the same day" if v == 0 else f"Booked {v} day{'s' if v != 1 else ''} ahead"
    if feature == "age":
        return f"Patient age {v}"
    if feature == "prior_noshows":
        return "No missed visits on record" if v == 0 else f"Missed {v} previous visit{'s' if v != 1 else ''}"
    if feature == "prior_appts":
        return "First recorded visit" if v == 0 else f"{v} previous visit{'s' if v != 1 else ''} on record"
    return f"{feature} = {value}"


@dataclass
class BucketExplainer:
    base_rate: float
    tables: dict[str, dict[int, tuple[float, int]]]  # feature -> bucket -> (rate, rows)

    @classmethod
    def fit(cls, frame: pd.DataFrame, label: pd.Series) -> BucketExplainer:
        tables: dict[str, dict[int, tuple[float, int]]] = {}
        for feature in BUCKETS:
            buckets = frame[feature].map(lambda v, f=feature: _bucket(f, v))
            grouped = label.groupby(buckets).agg(["mean", "size"])
            tables[feature] = {int(b): (float(r["mean"]), int(r["size"])) for b, r in grouped.iterrows()}
        return cls(base_rate=float(label.mean()), tables=tables)

    def explain(self, values: dict, limit: int = 3) -> tuple[Reason, ...]:
        candidates: list[tuple[float, Reason]] = []
        for feature, table in self.tables.items():
            value = values.get(feature)
            if value is None:
                continue
            rate, rows = table.get(_bucket(feature, float(value)), (self.base_rate, 0))
            lift = rate - self.base_rate
            if rows < MIN_BUCKET_ROWS or abs(lift) < MIN_LIFT:
                continue
            effect = "raises" if lift > 0 else "lowers"
            reason = Reason(code=f"{feature}_{effect}", text=_text(feature, value), effect=effect)
            candidates.append((abs(lift), reason))
        candidates.sort(key=lambda item: item[0], reverse=True)
        return tuple(reason for _, reason in candidates[:limit])
