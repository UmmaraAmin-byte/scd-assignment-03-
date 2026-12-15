"""Data access. All SQL lives here; other layers never build queries."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime

from noshow_risk.domain import (
    ATTENDED_STATUSES,
    STATUS_NO_SHOW,
    AppointmentRecord,
    ScoreResult,
)
from noshow_risk.rules.action_policy import Policy

_KNOWN_OUTCOMES = tuple(sorted(ATTENDED_STATUSES | {STATUS_NO_SHOW}))


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class AppointmentRepository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def get_for_scoring(self, pc_eid: int) -> AppointmentRecord | None:
        row = self.conn.execute(
            """SELECT e.pc_eid, e.pc_pid, e.pc_eventDate, e.pc_time, e.pc_facility, e.pc_apptstatus,
                      p.sex, p.DOB, p.hipaa_allowsms, p.hipaa_allowemail
               FROM openemr_postcalendar_events e
               LEFT JOIN patient_data p ON p.pid = CAST(e.pc_pid AS INTEGER)
               WHERE e.pc_eid = ?""",
            (pc_eid,),
        ).fetchone()
        if row is None:
            return None
        pid = int(row["pc_pid"]) if row["pc_pid"] not in (None, "", "0") else 0
        return AppointmentRecord(
            pc_eid=row["pc_eid"],
            pid=pid,
            event_date=date.fromisoformat(row["pc_eventDate"]),
            booked_at=datetime.fromisoformat(row["pc_time"]),
            facility_id=row["pc_facility"],
            status=row["pc_apptstatus"],
            sex=row["sex"] or "",
            dob=date.fromisoformat(row["DOB"]) if row["DOB"] else None,
            allow_sms=(row["hipaa_allowsms"] or "").upper() == "YES",
            allow_email=(row["hipaa_allowemail"] or "").upper() == "YES",
        )

    def history_counts(self, pid: int, before: date) -> tuple[int, int]:
        """Past appointments with a known outcome that happened before `before`."""
        marks = ",".join("?" * len(_KNOWN_OUTCOMES))
        row = self.conn.execute(
            f"""SELECT COUNT(*) AS n, COALESCE(SUM(pc_apptstatus = ?), 0) AS ns
                FROM openemr_postcalendar_events
                WHERE pc_pid = ? AND pc_eventDate < ? AND pc_apptstatus IN ({marks})""",
            (STATUS_NO_SHOW, str(pid), before.isoformat(), *_KNOWN_OUTCOMES),
        ).fetchone()
        return int(row["n"]), int(row["ns"])

    def insert_event(self, clean: dict, booked_at: datetime, user_id: int) -> int:
        """Simulates InsertEvent() + manage_tracker_status(): the booking itself."""
        cur = self.conn.execute(
            """INSERT INTO openemr_postcalendar_events
               (pc_catid, pc_aid, pc_pid, pc_title, pc_time, pc_hometext, pc_eventDate, pc_startTime,
                pc_duration, pc_apptstatus, pc_facility, pc_sendalertsms, pc_sendalertemail)
               VALUES (5, ?, ?, ?, ?, ?, ?, ?, ?, '-', ?, 'YES', 'YES')""",
            (
                str(user_id),
                str(clean["pid"]),
                clean["title"],
                booked_at.isoformat(timespec="seconds"),
                clean["comments"],
                clean["event_date"].isoformat(),
                clean["start_time"],
                clean["duration_min"] * 60,
                clean["facility_id"],
            ),
        )
        pc_eid = cur.lastrowid
        tracker = self.conn.execute(
            "INSERT INTO patient_tracker (eid, pid, apptdate, appttime, lastseq) VALUES (?, ?, ?, ?, '1')",
            (pc_eid, clean["pid"], clean["event_date"].isoformat(), clean["start_time"]),
        )
        self.conn.execute(
            "INSERT INTO patient_tracker_element VALUES (?, '1', '-', '', ?, ?)",
            (tracker.lastrowid, booked_at.isoformat(timespec="seconds"), str(user_id)),
        )
        self.conn.commit()
        return int(pc_eid)

    def patient_exists(self, pid: int) -> bool:
        return self.conn.execute("SELECT 1 FROM patient_data WHERE pid = ?", (pid,)).fetchone() is not None

    def facility_exists(self, facility_id: int) -> bool:
        return self.conn.execute("SELECT 1 FROM facility WHERE id = ?", (facility_id,)).fetchone() is not None

    def facilities(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT id, name FROM facility ORDER BY name").fetchall()

    def day_board(self, day: date, facility_id: int | None) -> list[sqlite3.Row]:
        """Patient Flow Board rows with the current risk score (if any)."""
        sql = """SELECT e.pc_eid, e.pc_pid, e.pc_eventDate, e.pc_startTime, e.pc_apptstatus, e.pc_title,
                        p.fname, p.lname, f.name AS facility, s.id AS score_id, s.band, s.source,
                        s.needs_review, s.score
                 FROM openemr_postcalendar_events e
                 LEFT JOIN patient_data p ON p.pid = CAST(e.pc_pid AS INTEGER)
                 LEFT JOIN facility f ON f.id = e.pc_facility
                 LEFT JOIN noshow_risk_score s ON s.pc_eid = e.pc_eid AND s.is_current = 1
                 WHERE e.pc_eventDate = ?"""
        params: list = [day.isoformat()]
        if facility_id:
            sql += " AND e.pc_facility = ?"
            params.append(facility_id)
        return self.conn.execute(sql + " ORDER BY e.pc_startTime, e.pc_eid", params).fetchall()

    def core_snapshot_hash(self) -> str:
        """Hash of every core appointment/patient row (used to prove the AI changes none)."""
        digest = hashlib.sha256()
        for table, key in (("openemr_postcalendar_events", "pc_eid"), ("patient_data", "pid")):
            for row in self.conn.execute(f"SELECT * FROM {table} ORDER BY {key}"):
                digest.update(repr(tuple(row)).encode())
        return digest.hexdigest()


class ScoreRepository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def save(self, result: ScoreResult, pid: int, model_version_id: int | None) -> int:
        with self.conn:  # one transaction: old row off, new row and reasons on
            self.conn.execute(
                "UPDATE noshow_risk_score SET is_current = 0 WHERE pc_eid = ? AND is_current = 1", (result.pc_eid,)
            )
            cur = self.conn.execute(
                """INSERT INTO noshow_risk_score (pc_eid, pid, score, rule_points, band, source, needs_review,
                       review_reason, model_version_id, features_json, action_plan_json, is_current, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)""",
                (
                    result.pc_eid,
                    pid,
                    result.score,
                    result.rule_points,
                    result.band.value,
                    result.source.value,
                    int(result.needs_review),
                    result.review_reason,
                    model_version_id,
                    json.dumps(result.features, sort_keys=True),
                    json.dumps(list(result.actions)),
                    _now(),
                ),
            )
            score_id = int(cur.lastrowid)
            self.conn.executemany(
                "INSERT INTO noshow_risk_reason (score_id, rank, reason_code, reason_text, effect) VALUES (?,?,?,?,?)",
                [(score_id, i, r.code, r.text, r.effect) for i, r in enumerate(result.reasons, start=1)],
            )
        return score_id

    def get(self, score_id: int) -> sqlite3.Row | None:
        return self.conn.execute(
            """SELECT s.*, m.version_tag, e.pc_eventDate, e.pc_startTime, e.pc_title, e.pc_pid,
                      p.fname, p.lname, f.name AS facility
               FROM noshow_risk_score s
               JOIN openemr_postcalendar_events e ON e.pc_eid = s.pc_eid
               LEFT JOIN patient_data p ON p.pid = s.pid
               LEFT JOIN facility f ON f.id = e.pc_facility
               LEFT JOIN noshow_model_version m ON m.id = s.model_version_id
               WHERE s.id = ?""",
            (score_id,),
        ).fetchone()

    def reasons(self, score_id: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM noshow_risk_reason WHERE score_id = ? ORDER BY rank", (score_id,)
        ).fetchall()

    def current_for(self, pc_eid: int) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM noshow_risk_score WHERE pc_eid = ? AND is_current = 1", (pc_eid,)
        ).fetchone()

    def queue(self, start: date, days: int, only: str | None) -> list[sqlite3.Row]:
        """Risk Review Queue: current High or Needs-review scores from `start` to `start + days` inclusive."""
        end = date.fromordinal(start.toordinal() + days)  # D-04: the last day of the window is included
        where = "(s.band = 'high' OR s.needs_review = 1)"
        if only == "high":
            where = "s.band = 'high'"
        elif only == "review":
            where = "s.needs_review = 1"
        return self.conn.execute(
            f"""SELECT s.id AS score_id, s.band, s.source, s.needs_review, s.score, e.pc_eid, e.pc_eventDate,
                       e.pc_startTime, p.fname, p.lname, f.name AS facility,
                       (SELECT reason_text FROM noshow_risk_reason r WHERE r.score_id = s.id AND r.rank = 1)
                           AS top_reason,
                       (SELECT decision FROM noshow_risk_review v WHERE v.score_id = s.id
                           ORDER BY v.id DESC LIMIT 1) AS last_decision
                FROM noshow_risk_score s
                JOIN openemr_postcalendar_events e ON e.pc_eid = s.pc_eid
                LEFT JOIN patient_data p ON p.pid = s.pid
                LEFT JOIN facility f ON f.id = e.pc_facility
                WHERE s.is_current = 1 AND {where} AND e.pc_eventDate >= ? AND e.pc_eventDate <= ?
                ORDER BY e.pc_eventDate, e.pc_startTime, s.id""",
            (start.isoformat(), end.isoformat()),
        ).fetchall()


class ReviewRepository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def save(self, score_id: int, reviewer_id: int, review: dict) -> int:
        cur = self.conn.execute(
            """INSERT INTO noshow_risk_review (score_id, reviewer_id, decision, band_override, call_outcome,
                   feedback, comment, reviewed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                score_id,
                reviewer_id,
                review["decision"],
                review.get("band_override"),
                review["call_outcome"],
                review.get("feedback"),
                review.get("comment"),
                _now(),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def for_score(self, score_id: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM noshow_risk_review WHERE score_id = ? ORDER BY id", (score_id,)
        ).fetchall()

    def pending_count(self) -> int:
        row = self.conn.execute(
            """SELECT COUNT(*) FROM noshow_risk_score s WHERE s.is_current = 1
               AND (s.band = 'high' OR s.needs_review = 1)
               AND NOT EXISTS (SELECT 1 FROM noshow_risk_review v WHERE v.score_id = s.id)"""
        ).fetchone()
        return int(row[0])


class ScoringLogRepository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def add(
        self,
        pc_eid: int,
        event_type: str,
        latency_ms: float | None,
        score_id: int | None = None,
        model_version_id: int | None = None,
        error_code: str | None = None,
    ) -> None:
        self.conn.execute(
            """INSERT INTO noshow_scoring_log (pc_eid, score_id, model_version_id, event_type, latency_ms,
                   error_code, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (pc_eid, score_id, model_version_id, event_type, latency_ms, error_code, _now()),
        )
        self.conn.commit()

    def summary(self) -> dict:
        rows = self.conn.execute("SELECT event_type, COUNT(*) AS n FROM noshow_scoring_log GROUP BY event_type")
        counts = {r["event_type"]: r["n"] for r in rows}
        lat = [
            r[0]
            for r in self.conn.execute(
                "SELECT latency_ms FROM noshow_scoring_log WHERE event_type = 'scored' ORDER BY latency_ms"
            )
        ]
        p95 = lat[int(0.95 * (len(lat) - 1))] if lat else None
        return {"counts": counts, "p95_latency_ms": p95, "scored": len(lat)}


class PolicyRepository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def active(self) -> Policy:
        row = self.conn.execute(
            "SELECT * FROM noshow_policy_config WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return Policy()
        return Policy(
            row["high_threshold"],
            row["medium_threshold"],
            row["review_margin"],
            row["extra_reminder_hours"],
            row["review_window_days"],
            row["active_scorer"],
            row["rule_high_points"],
            row["rule_medium_points"],
        )

    def save(self, policy: Policy, user_id: int | None) -> int:
        policy.validate()
        with self.conn:  # old rows are kept for history
            self.conn.execute("UPDATE noshow_policy_config SET is_active = 0 WHERE is_active = 1")
            cur = self.conn.execute(
                """INSERT INTO noshow_policy_config (high_threshold, medium_threshold, review_margin,
                       extra_reminder_hours, review_window_days, active_scorer, rule_high_points,
                       rule_medium_points, is_active, updated_by, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)""",
                (
                    policy.high_threshold,
                    policy.medium_threshold,
                    policy.review_margin,
                    policy.extra_reminder_hours,
                    policy.review_window_days,
                    policy.active_scorer,
                    policy.rule_high_points,
                    policy.rule_medium_points,
                    user_id,
                    _now(),
                ),
            )
        return int(cur.lastrowid)


@dataclass(frozen=True)
class ActiveModel:
    id: int
    version_tag: str
    row_count: int
    noshow_count: int


class ModelRegistryRepository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def register(self, card: dict, status: str, approved_by: int | None = None) -> int:
        with self.conn:
            cur = self.conn.execute(
                """INSERT INTO noshow_model_version (version_tag, algorithm, feature_schema_version, trained_at,
                       metrics_json, calibration_method, file_uri, sha256, status, approved_by, approved_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    card["version_tag"],
                    card["algorithm"],
                    card["feature_schema_version"],
                    card["trained_at"],
                    json.dumps(card.get("metrics", {})),
                    card.get("calibration_method"),
                    card.get("file_uri"),
                    card.get("sha256"),
                    status,
                    approved_by,
                    _now() if approved_by else None,
                ),
            )
            model_id = int(cur.lastrowid)
            ds = card.get("training_dataset")
            if ds:
                self.conn.execute(
                    """INSERT INTO noshow_training_dataset (model_version_id, file_uri, sha256, row_count,
                           noshow_count, period_start, period_end, created_at) VALUES (?,?,?,?,?,?,?,?)""",
                    (
                        model_id,
                        ds["file_uri"],
                        ds["sha256"],
                        ds["row_count"],
                        ds["noshow_count"],
                        ds["period_start"],
                        ds["period_end"],
                        _now(),
                    ),
                )
        return model_id

    def activate(self, model_id: int, approved_by: int) -> None:
        with self.conn:
            self.conn.execute("UPDATE noshow_model_version SET status = 'retired' WHERE status = 'active'")
            self.conn.execute(
                "UPDATE noshow_model_version SET status = 'active', approved_by = ?, approved_at = ? WHERE id = ?",
                (approved_by, _now(), model_id),
            )

    def active(self) -> ActiveModel | None:
        row = self.conn.execute(
            """SELECT m.id, m.version_tag, COALESCE(d.row_count, 0) AS rc, COALESCE(d.noshow_count, 0) AS nc
               FROM noshow_model_version m LEFT JOIN noshow_training_dataset d ON d.model_version_id = m.id
               WHERE m.status = 'active' ORDER BY m.id DESC LIMIT 1"""
        ).fetchone()
        return ActiveModel(row["id"], row["version_tag"], row["rc"], row["nc"]) if row else None

    def all(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM noshow_model_version ORDER BY id DESC").fetchall()


class UserRepository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def by_username(self, username: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM users WHERE username = ? AND active = 1", (username,)).fetchone()


@dataclass
class Repositories:
    """All repositories sharing one connection (handed to the services)."""

    conn: sqlite3.Connection

    def __post_init__(self) -> None:
        self.appointments = AppointmentRepository(self.conn)
        self.scores = ScoreRepository(self.conn)
        self.reviews = ReviewRepository(self.conn)
        self.logs = ScoringLogRepository(self.conn)
        self.policy = PolicyRepository(self.conn)
        self.models = ModelRegistryRepository(self.conn)
        self.users = UserRepository(self.conn)
