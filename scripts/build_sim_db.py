"""Build the SQLite simulation of the OpenEMR workflow tables from the dataset.

Usage:  python scripts/build_sim_db.py [--db data/openemr_sim.sqlite] [--today 2016-06-01]

Appointments before --today keep their real outcome ('?' no show or '>'
checked out); appointments on or after --today are open ('-'), as they would
be in a running clinic. Registers models/active as the approved model and
loads config/policy.json as the active policy.
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from common import CLINIC_TODAY, RAW_CSV, ROOT
from noshow_risk.data.db import connect, init_schema
from noshow_risk.data.repositories import Repositories
from noshow_risk.features.dataset import load_kaggle
from noshow_risk.rules.action_policy import Policy

USERS = [  # id, username, fname, lname, acl
    (1, "admin", "Clinic", "Administrator", "admin,noshow_view,noshow_act"),
    (2, "fdesk", "Front", "Desk", "noshow_view,noshow_act"),
    (3, "clerk", "Billing", "Clerk", ""),
]
APPT_STATUSES = [
    ("-", "- None", 1),
    ("*", "* Reminder done", 2),
    ("?", "? No show", 3),
    ("@", "@ Arrived", 4),
    ("x", "x Canceled", 5),
    ("%", "% Canceled < 24h", 6),
    (">", "> Checked out", 7),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=str(ROOT / "data" / "openemr_sim.sqlite"))
    parser.add_argument("--today", default=CLINIC_TODAY)
    parser.add_argument("--no-model", action="store_true", help="do not register a model (rule-only)")
    args = parser.parse_args()

    db_path = ROOT / args.db if not args.db.startswith("/") else args.db
    if str(db_path) != ":memory:":
        from pathlib import Path

        Path(db_path).unlink(missing_ok=True)
    conn = connect(db_path)
    init_schema(conn)
    frame = load_kaggle(RAW_CSV)
    today = pd.Timestamp(args.today)
    # D-01 fix: an appointment booked after the clinic date cannot exist yet in a running clinic.
    future_bookings = frame["booked_at"].dt.normalize() > today
    frame = frame[~future_bookings].reset_index(drop=True)

    fac = frame.drop_duplicates("facility_id").sort_values("facility_id")
    conn.executemany(
        "INSERT INTO facility (id, name) VALUES (?, ?)",
        [(int(r.facility_id), r.neighbourhood.title()) for r in fac.itertuples()],
    )
    conn.executemany("INSERT INTO users (id, username, fname, lname, acl) VALUES (?,?,?,?,?)", USERS)
    conn.execute("INSERT INTO openemr_postcalendar_categories VALUES (5, 'Office Visit', 900, 0, 1)")
    conn.executemany(
        "INSERT INTO list_options (list_id, option_id, title, seq) VALUES ('apptstat', ?, ?, ?)", APPT_STATUSES
    )

    pats = frame.drop_duplicates("pid")
    conn.executemany(
        "INSERT INTO patient_data (id, pid, fname, lname, DOB, sex, hipaa_allowsms, hipaa_allowemail) "
        "VALUES (?, ?, 'Patient', ?, ?, ?, 'YES', 'NO')",
        [(int(r.pid), int(r.pid), f"#{int(r.pid)}", r.dob.date().isoformat(), r.sex) for r in pats.itertuples()],
    )

    # The dataset has no clock times: give each facility-day 15-minute slots from 08:00.
    slot = frame.groupby(["event_date", "facility_id"]).cumcount()
    minutes = 8 * 60 + (slot * 15) % (9 * 60)
    status = frame["label"].map({1: "?", 0: ">"}).where(frame["event_date"] < today, "-")
    rows = [
        (
            int(r.pc_eid),
            str(int(r.pid)),
            r.booked_at.isoformat(timespec="seconds"),
            r.event_date.date().isoformat(),
            f"{m // 60:02d}:{m % 60:02d}:00",
            st,
            int(r.facility_id),
        )
        for r, m, st in zip(frame.itertuples(), minutes, status, strict=True)
    ]
    conn.executemany(
        "INSERT INTO openemr_postcalendar_events (pc_eid, pc_catid, pc_aid, pc_pid, pc_title, pc_time, "
        "pc_eventDate, pc_startTime, pc_duration, pc_apptstatus, pc_facility, pc_sendalertsms) "
        "VALUES (?, 5, '1', ?, 'Office Visit', ?, ?, ?, 900, ?, ?, 'YES')",
        rows,
    )
    conn.commit()

    repos = Repositories(conn)
    policy_file = ROOT / "config" / "policy.json"
    policy = Policy(**json.loads(policy_file.read_text())) if policy_file.exists() else Policy()
    card_file = ROOT / "models" / "active" / "model_card.json"
    if args.no_model or not card_file.exists():
        policy = Policy(**{**policy.__dict__, "active_scorer": "rule"})
    else:
        card = json.loads(card_file.read_text())
        model_id = repos.models.register(card, "candidate")
        repos.models.activate(model_id, approved_by=1)
    repos.policy.save(policy, user_id=1)
    print(
        f"built {db_path}: {len(rows)} appointments, {len(pats)} patients, {len(fac)} facilities; "
        f"today={args.today}; scorer={policy.active_scorer}; skipped {int(future_bookings.sum())} future bookings"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
