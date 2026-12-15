"""Loads the public Kaggle 'Medical Appointment No Shows' file and maps it to
the OpenEMR fields used in this workflow.

Mapping (the dataset has no names, providers or visit categories):
    AppointmentID   -> openemr_postcalendar_events.pc_eid
    PatientId       -> patient_data.pid (dense 1..N, original id is not kept)
    AppointmentDay  -> pc_eventDate
    ScheduledDay    -> pc_time (booking time)
    Neighbourhood   -> facility (one facility per neighbourhood, ids by name)
    Gender          -> patient_data.sex ('Female' / 'Male')
    Age             -> patient_data.DOB = 1 January of (year of first visit - age)
    No-show         -> pc_apptstatus '?' (no show) or '>' (checked out)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

EXTRA_COLUMNS = {
    "Scholarship": "scholarship",
    "Hipertension": "hypertension",
    "Diabetes": "diabetes",
    "Alcoholism": "alcoholism",
    "Handcap": "handicap",
    "SMS_received": "sms_received",
}


def load_kaggle(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw = raw.rename(columns=EXTRA_COLUMNS)
    frame = pd.DataFrame(
        {
            "pc_eid": raw["AppointmentID"].astype(int),
            "patient_key": raw["PatientId"].astype("int64"),
            "event_date": pd.to_datetime(raw["AppointmentDay"]).dt.tz_localize(None).dt.normalize(),
            "booked_at": pd.to_datetime(raw["ScheduledDay"]).dt.tz_localize(None),
            "neighbourhood": raw["Neighbourhood"].astype(str),
            "sex": raw["Gender"].map({"F": "Female", "M": "Male"}),
            "age_raw": raw["Age"].astype(int),
            "label": (raw["No-show"] == "Yes").astype(int),
        }
    )
    for col in EXTRA_COLUMNS.values():
        frame[col] = raw[col].astype(int)
    names = sorted(frame["neighbourhood"].unique())
    frame["facility_id"] = frame["neighbourhood"].map({n: i for i, n in enumerate(names, start=1)})
    keys = sorted(frame["patient_key"].unique())
    frame["pid"] = frame["patient_key"].map({k: i for i, k in enumerate(keys, start=1)}).astype("int64")
    first = frame.sort_values(["event_date", "pc_eid"]).groupby("pid").first()
    dob_year = first["event_date"].dt.year - first["age_raw"]
    frame["dob"] = frame["pid"].map(pd.to_datetime(dob_year.astype(str) + "-01-01"))
    return frame.drop(columns=["patient_key"]).sort_values(["event_date", "pc_eid"]).reset_index(drop=True)
