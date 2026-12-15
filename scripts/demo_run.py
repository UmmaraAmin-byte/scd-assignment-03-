"""One complete real operation, recorded with screenshots and logs (Q1c).

Usage:  python scripts/demo_run.py [--out reports/run]

1. Scores the open appointments of 2016-06-08 at Jardim Camburi (facility 39)
   through the service, like the queued jobs after each booking.
2. Starts the web app, logs in as front desk, books an appointment for a
   patient with earlier no-shows, opens the result, saves a review.
3. Restarts the app with the model files missing (failure) and books again.
4. Writes screenshots, the log lines and the database rows of the booking.
Needs: data/openemr_sim.sqlite and models/active (see README), Playwright.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

from common import ROOT
from noshow_risk.config import Settings
from noshow_risk.data.db import connect
from noshow_risk.runtime import Runtime
from noshow_risk.web.app import create_app

PID, FACILITY, DAY = "10039", "39", "2016-06-08"


def settings_for(db: Path, log: Path, model_dir: Path) -> Settings:
    return Settings(
        db_path=db,
        model_dir=model_dir,
        log_path=log,
        scorer="local",
        timeout_ms=300,
        today=__import__("datetime").date(2016, 6, 1),
        secret_key="demo-only",
    )


def serve(app, port: int):
    server = make_server("127.0.0.1", port, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="reports/run")
    args = parser.parse_args()
    out = ROOT / args.out
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    db = out / "demo.sqlite"
    shutil.copy(ROOT / "data" / "openemr_sim.sqlite", db)
    log = out / "scoring.jsonl"
    settings = settings_for(db, log, ROOT / "models" / "active")

    rt = Runtime.create(settings)
    conn = connect(db)
    service = rt.scoring_service(conn)
    eids = [
        r[0]
        for r in conn.execute(
            "SELECT pc_eid FROM openemr_postcalendar_events WHERE pc_eventDate = ? AND pc_facility = ?", (DAY, FACILITY)
        )
    ]
    for eid in eids:
        service.score_appointment(eid)
    conn.close()

    app = create_app(settings)
    server = serve(app, 5057)
    base = "http://127.0.0.1:5057"
    shots = {}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 860}, device_scale_factor=1.5)
        page.goto(f"{base}/login")
        page.select_option("#username", "fdesk")
        page.click("button[type=submit]")
        page.goto(f"{base}/book")
        page.fill("#pid", PID)
        page.select_option("#facility_id", FACILITY)
        page.fill("#event_date", DAY)
        page.fill("input[name=hour]", "16")
        page.fill("input[name=minute]", "45")
        page.fill("#comments", "Follow-up visit")
        page.screenshot(path=str(out / "01_book_form.png"), full_page=True)
        page.click("button[type=submit]")
        page.wait_for_load_state()
        flash = page.inner_text(".flash")
        shots["booking_message"] = flash
        page.screenshot(path=str(out / "02_flowboard_after_booking.png"))
        page.locator("tr", has_text=f"#{PID}").scroll_into_view_if_needed()
        page.screenshot(path=str(out / "02b_flowboard_new_row.png"))
        page.locator("tr", has_text=f"#{PID}").locator("a.chip").click()
        page.wait_for_load_state()
        page.screenshot(path=str(out / "03_score_detail.png"), full_page=True)
        page.select_option("select[name=decision]", "accept")
        page.select_option("select[name=call_outcome]", "called_confirmed")
        page.select_option("select[name=feedback]", "about_right")
        page.click("text=Save review")
        page.wait_for_load_state()
        page.screenshot(path=str(out / "04_queue_after_review.png"), full_page=False)
        page.goto(f"{base}/queue?filter=review")
        page.screenshot(path=str(out / "05_queue_needs_review.png"), full_page=False)
        page.goto(f"{base}/login")
        page.select_option("#username", "admin")
        page.click("button[type=submit]")
        page.goto(f"{base}/settings")
        page.screenshot(path=str(out / "06_settings_monitoring.png"), full_page=True)
        page.goto(f"{base}/login")
        page.select_option("#username", "clerk")
        page.click("button[type=submit]")
        resp = page.goto(f"{base}/queue")
        shots["clerk_queue_status"] = resp.status
        server.shutdown()

        # ---- failure: model files missing -> rule fallback, booking still works
        broken = settings_for(db, log, out / "missing_model")
        server2 = serve(create_app(broken), 5058)
        base2 = "http://127.0.0.1:5058"
        page.goto(f"{base2}/login")
        page.select_option("#username", "fdesk")
        page.click("button[type=submit]")
        page.goto(f"{base2}/book")
        page.fill("#pid", PID)
        page.select_option("#facility_id", FACILITY)
        page.fill("#event_date", "2016-06-07")
        page.click("button[type=submit]")
        page.wait_for_load_state()
        shots["fallback_message"] = page.inner_text(".flash")
        page.screenshot(path=str(out / "07_fallback_flowboard.png"))
        page.locator("tr", has_text=f"#{PID}").scroll_into_view_if_needed()
        page.screenshot(path=str(out / "07b_fallback_new_row.png"))
        page.locator("tr", has_text=f"#{PID}").locator("a.chip").click()
        page.wait_for_load_state()
        page.screenshot(path=str(out / "08_fallback_detail.png"), full_page=True)
        browser.close()
        server2.shutdown()

    # ---- evidence: database rows and log lines of the bookings
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    booked = [
        dict(r)
        for r in c.execute(
            "SELECT pc_eid, pc_pid, pc_time, pc_eventDate, pc_startTime, pc_apptstatus, pc_facility, pc_hometext "
            "FROM openemr_postcalendar_events WHERE pc_pid = ? AND pc_eventDate >= '2016-06-01' ORDER BY pc_eid",
            (PID,),
        )
    ]
    eids = [b["pc_eid"] for b in booked]
    marks = ",".join("?" * len(eids))
    evidence = {
        "messages": shots,
        "appointments": booked,
        "scores": [dict(r) for r in c.execute(f"SELECT * FROM noshow_risk_score WHERE pc_eid IN ({marks})", eids)],
        "reasons": [
            dict(r)
            for r in c.execute(
                f"SELECT r.* FROM noshow_risk_reason r JOIN noshow_risk_score s ON s.id = r.score_id "
                f"WHERE s.pc_eid IN ({marks})",
                eids,
            )
        ],
        "reviews": [
            dict(r)
            for r in c.execute(
                f"SELECT v.* FROM noshow_risk_review v JOIN noshow_risk_score s ON s.id = v.score_id "
                f"WHERE s.pc_eid IN ({marks})",
                eids,
            )
        ],
        "scoring_log": [
            dict(r) for r in c.execute(f"SELECT * FROM noshow_scoring_log WHERE pc_eid IN ({marks})", eids)
        ],
        "day_scored": len([1 for _ in c.execute("SELECT 1 FROM noshow_risk_score WHERE is_current=1")]),
    }
    c.close()
    lines = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
    evidence["log_lines"] = [x for x in lines if x.get("pc_eid") in eids or x.get("event") != "scoring"]
    (out / "evidence.json").write_text(json.dumps(evidence, indent=2, default=str))
    os.remove(db)
    print(json.dumps(shots, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
