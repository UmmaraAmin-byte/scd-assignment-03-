-- SQLite simulation of the OpenEMR 8.6.0 tables used by the appointment
-- workflow (columns not used by the workflow are omitted), plus the new
-- noshow_ tables designed in Assignment 2. Existing tables keep OpenEMR's
-- quirks on purpose: pc_pid and pc_aid are text, and no foreign keys are
-- declared between core tables. New tables declare real foreign keys.

PRAGMA foreign_keys = ON;

-- ---------- existing OpenEMR tables (unchanged design) ----------
CREATE TABLE IF NOT EXISTS facility (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    phone TEXT,
    service_location INTEGER NOT NULL DEFAULT 1,
    billing_location INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    fname TEXT,
    lname TEXT,
    facility_id INTEGER,
    calendar INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    acl TEXT NOT NULL DEFAULT ''   -- simulates OpenEMR ACL groups, comma separated
);

CREATE TABLE IF NOT EXISTS patient_data (
    id INTEGER,
    pid INTEGER NOT NULL UNIQUE,
    fname TEXT,
    lname TEXT,
    DOB TEXT,
    sex TEXT,
    phone_cell TEXT,
    email TEXT,
    hipaa_allowsms TEXT NOT NULL DEFAULT 'NO',
    hipaa_allowemail TEXT NOT NULL DEFAULT 'NO'
);

CREATE TABLE IF NOT EXISTS openemr_postcalendar_categories (
    pc_catid INTEGER PRIMARY KEY,
    pc_catname TEXT,
    pc_duration INTEGER,
    pc_cattype INTEGER,
    pc_active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS list_options (
    list_id TEXT NOT NULL,
    option_id TEXT NOT NULL,
    title TEXT,
    seq INTEGER,
    PRIMARY KEY (list_id, option_id)
);

CREATE TABLE IF NOT EXISTS openemr_postcalendar_events (
    pc_eid INTEGER PRIMARY KEY,
    pc_catid INTEGER,
    pc_aid TEXT,
    pc_pid TEXT,
    pc_title TEXT,
    pc_time TEXT,
    pc_hometext TEXT,
    pc_eventDate TEXT NOT NULL,
    pc_startTime TEXT,
    pc_duration INTEGER,
    pc_apptstatus TEXT NOT NULL DEFAULT '-',
    pc_facility INTEGER,
    pc_recurrtype INTEGER NOT NULL DEFAULT 0,
    pc_sendalertsms TEXT NOT NULL DEFAULT 'NO',
    pc_sendalertemail TEXT NOT NULL DEFAULT 'NO'
);
CREATE INDEX IF NOT EXISTS idx_events_pid_date ON openemr_postcalendar_events (pc_pid, pc_eventDate);
CREATE INDEX IF NOT EXISTS idx_events_date_fac ON openemr_postcalendar_events (pc_eventDate, pc_facility);

CREATE TABLE IF NOT EXISTS patient_tracker (
    id INTEGER PRIMARY KEY,
    eid INTEGER,
    pid INTEGER,
    apptdate TEXT,
    appttime TEXT,
    encounter INTEGER NOT NULL DEFAULT 0,
    lastseq TEXT
);

CREATE TABLE IF NOT EXISTS patient_tracker_element (
    pt_tracker_id INTEGER,
    seq TEXT,
    status TEXT,
    room TEXT,
    start_datetime TEXT,
    user TEXT
);

-- ---------- new tables (Assignment 2, Table 3.1) ----------
CREATE TABLE IF NOT EXISTS noshow_model_version (
    id INTEGER PRIMARY KEY,
    version_tag TEXT NOT NULL UNIQUE,
    algorithm TEXT NOT NULL,
    feature_schema_version TEXT NOT NULL,
    trained_at TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    calibration_method TEXT,
    file_uri TEXT,
    sha256 TEXT,
    status TEXT NOT NULL CHECK (status IN ('candidate','active','retired','rejected')),
    approved_by INTEGER REFERENCES users (id),
    approved_at TEXT
);

CREATE TABLE IF NOT EXISTS noshow_training_dataset (
    id INTEGER PRIMARY KEY,
    model_version_id INTEGER NOT NULL UNIQUE REFERENCES noshow_model_version (id),
    file_uri TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    noshow_count INTEGER NOT NULL,
    period_start TEXT NOT NULL,
    period_end TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS noshow_policy_config (
    id INTEGER PRIMARY KEY,
    high_threshold REAL NOT NULL,
    medium_threshold REAL NOT NULL,
    review_margin REAL NOT NULL,
    extra_reminder_hours INTEGER NOT NULL,
    review_window_days INTEGER NOT NULL,
    active_scorer TEXT NOT NULL CHECK (active_scorer IN ('model','rule')),
    rule_high_points INTEGER NOT NULL DEFAULT 5,
    rule_medium_points INTEGER NOT NULL DEFAULT 3,
    is_active INTEGER NOT NULL DEFAULT 1,
    updated_by INTEGER REFERENCES users (id),
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS noshow_risk_score (
    id INTEGER PRIMARY KEY,
    pc_eid INTEGER NOT NULL REFERENCES openemr_postcalendar_events (pc_eid),
    pid INTEGER NOT NULL REFERENCES patient_data (pid),
    score REAL,
    rule_points INTEGER,
    band TEXT NOT NULL CHECK (band IN ('low','medium','high')),
    source TEXT NOT NULL CHECK (source IN ('model','rule')),
    needs_review INTEGER NOT NULL,
    review_reason TEXT,
    model_version_id INTEGER REFERENCES noshow_model_version (id),
    features_json TEXT NOT NULL,
    action_plan_json TEXT NOT NULL,
    is_current INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    CHECK ((source = 'model' AND score BETWEEN 0 AND 1 AND rule_points IS NULL)
        OR (source = 'rule' AND score IS NULL AND rule_points IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS idx_score_current ON noshow_risk_score (pc_eid, is_current);

CREATE TABLE IF NOT EXISTS noshow_risk_reason (
    id INTEGER PRIMARY KEY,
    score_id INTEGER NOT NULL REFERENCES noshow_risk_score (id) ON DELETE CASCADE,
    rank INTEGER NOT NULL CHECK (rank BETWEEN 1 AND 3),
    reason_code TEXT NOT NULL,
    reason_text TEXT NOT NULL,
    effect TEXT NOT NULL CHECK (effect IN ('raises','lowers'))
);

CREATE TABLE IF NOT EXISTS noshow_risk_review (
    id INTEGER PRIMARY KEY,
    score_id INTEGER NOT NULL REFERENCES noshow_risk_score (id),
    reviewer_id INTEGER NOT NULL REFERENCES users (id),
    decision TEXT NOT NULL CHECK (decision IN ('accept','edit','reject')),
    band_override TEXT CHECK (band_override IN ('low','medium','high')),
    call_outcome TEXT NOT NULL CHECK (call_outcome IN
        ('called_confirmed','called_rescheduled','called_no_answer','not_called')),
    feedback TEXT CHECK (feedback IN ('about_right','too_high','too_low')),
    comment TEXT,
    reviewed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS noshow_scoring_log (
    id INTEGER PRIMARY KEY,
    pc_eid INTEGER NOT NULL,
    score_id INTEGER REFERENCES noshow_risk_score (id),
    model_version_id INTEGER,
    event_type TEXT NOT NULL CHECK (event_type IN ('scored','fallback_rule','timeout','invalid_output',
        'invalid_input','error','skipped_no_data','skipped_ineligible')),
    latency_ms REAL,
    error_code TEXT,
    created_at TEXT NOT NULL
);

-- modified existing table (Assignment 2): two new columns on notification_log
CREATE TABLE IF NOT EXISTS notification_log (
    iLogId INTEGER PRIMARY KEY,
    pid INTEGER,
    pc_eid INTEGER,
    type TEXT CHECK (type IN ('SMS','Email')),
    message TEXT,
    pc_eventDate TEXT,
    dSentDateTime TEXT,
    trigger_source TEXT NOT NULL DEFAULT 'standard' CHECK (trigger_source IN ('standard','risk_extra')),
    score_id INTEGER REFERENCES noshow_risk_score (id)
);
