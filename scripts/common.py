"""Shared helpers for the command-line scripts (data loading and the split)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from noshow_risk.features.dataset import load_kaggle  # noqa: E402
from noshow_risk.features.feature_builder import offline_features, valid_mask  # noqa: E402

RAW_CSV = ROOT / "data" / "raw" / "KaggleV2-May-2016.csv"
EXPECTED_SHA256 = "9132d3e7d0246617df9041d3764f20ad6f08e7b0d9f0997fa254fc5e52eda27d"

# Temporal split by appointment date (train on the past, test on the future).
TRAIN_END = pd.Timestamp("2016-05-20")   # train: 2016-04-29 .. 2016-05-20
VAL_END = pd.Timestamp("2016-05-31")     # validation: 2016-05-24 .. 2016-05-31
# test: 2016-06-01 .. 2016-06-08 (also the "clinic today" period of the demo database)
CLINIC_TODAY = "2016-06-01"


def load_all() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Return (raw frame, features, valid mask)."""
    frame = load_kaggle(RAW_CSV)
    features = offline_features(frame)
    return frame, features, valid_mask(features)


def split_masks(frame: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "train": frame["event_date"] <= TRAIN_END,
        "val": (frame["event_date"] > TRAIN_END) & (frame["event_date"] <= VAL_END),
        "test": frame["event_date"] > VAL_END,
    }
