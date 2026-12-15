"""Feature definitions (schema 1.0).

``build_features`` is the online version used for every live scoring call.
``offline_features`` computes exactly the same features for a whole table at
once (training and evaluation). The test ``test_feature_parity`` checks that
both give identical values on real rows.

Only derived values are produced: no names, contact details or dates of birth
leave this module (privacy requirement AI-01).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from noshow_risk.domain import FEATURE_NAMES, AppointmentRecord, FeatureVector


def age_on(dob: date, day: date) -> int:
    return day.year - dob.year - ((day.month, day.day) < (dob.month, dob.day))


def build_features(appt: AppointmentRecord, history: tuple[int, int]) -> FeatureVector:
    prior_appts, prior_noshows = history
    booked_day = appt.booked_at.date()
    sex_map = {"Male": 1, "Female": 0}
    values = {
        "age": age_on(appt.dob, appt.event_date) if appt.dob else None,
        "sex_male": sex_map.get(appt.sex),
        "lead_days": (appt.event_date - booked_day).days,
        "weekday": appt.event_date.weekday(),
        "facility_id": appt.facility_id,
        "prior_appts": prior_appts,
        "prior_noshows": prior_noshows,
        "prior_noshow_rate": (prior_noshows / prior_appts) if prior_appts else None,
    }
    return FeatureVector(pc_eid=appt.pc_eid, values=values)


def offline_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Vectorised features. ``frame`` needs: pc_eid, pid, event_date, booked_at,
    facility_id, sex, dob, label (label is used only for history counts)."""
    event = pd.to_datetime(frame["event_date"])
    booked_day = pd.to_datetime(frame["booked_at"]).dt.normalize()
    dob = pd.to_datetime(frame["dob"])
    before_birthday = (event.dt.month * 100 + event.dt.day) < (dob.dt.month * 100 + dob.dt.day)
    out = pd.DataFrame(index=frame.index)
    out["age"] = event.dt.year - dob.dt.year - before_birthday.astype(int)
    out["sex_male"] = frame["sex"].map({"Male": 1, "Female": 0})
    out["lead_days"] = (event - booked_day).dt.days
    out["weekday"] = event.dt.dayofweek
    out["facility_id"] = frame["facility_id"].astype(int)

    # Leakage-safe history: only appointments whose date is before the booking day.
    day_num = (event - pd.Timestamp("2000-01-01")).dt.days.to_numpy()
    booked_num = (booked_day - pd.Timestamp("2000-01-01")).dt.days.to_numpy()
    pid = frame["pid"].to_numpy(dtype=np.int64)
    key = pid * 100_000 + day_num
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    cum_noshow = np.concatenate([[0], np.cumsum(frame["label"].to_numpy()[order])])
    lo = np.searchsorted(sorted_key, pid * 100_000, side="left")
    hi = np.searchsorted(sorted_key, pid * 100_000 + booked_num, side="left")
    hi = np.maximum(hi, lo)  # booked before 2000 cannot happen, but keep counts non-negative
    out["prior_appts"] = hi - lo
    out["prior_noshows"] = cum_noshow[hi] - cum_noshow[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        out["prior_noshow_rate"] = np.where(out["prior_appts"] > 0,
                                            out["prior_noshows"] / out["prior_appts"].replace(0, 1), np.nan)
    return out[list(FEATURE_NAMES)]


def valid_mask(features: pd.DataFrame) -> pd.Series:
    """Same ranges as validation.input_validator.validate_features."""
    return features["age"].between(0, 120) & features["lead_days"].between(0, 365) & features["sex_male"].notna()
