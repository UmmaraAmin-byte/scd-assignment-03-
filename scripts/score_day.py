"""Score every open appointment of one day through the real service path.

Usage:  python scripts/score_day.py --date 2016-06-01 [--facility 39] [--limit N]

Simulates the queued scoring jobs created by the 'appointment.set' event.
Prints a summary with measured latency.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections import Counter

from common import ROOT  # noqa: F401  (sets sys.path)

from noshow_risk.config import get_settings
from noshow_risk.data.db import connect
from noshow_risk.runtime import Runtime


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True)
    parser.add_argument("--facility", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    settings = get_settings()
    runtime = Runtime.create(settings)
    conn = connect(settings.db_path)
    service = runtime.scoring_service(conn)
    sql = "SELECT pc_eid FROM openemr_postcalendar_events WHERE pc_eventDate = ?"
    params: list = [args.date]
    if args.facility:
        sql += " AND pc_facility = ?"
        params.append(args.facility)
    eids = [r[0] for r in conn.execute(sql + " ORDER BY pc_eid", params)][: args.limit]

    events, bands, total_ms, model_ms = Counter(), Counter(), [], []
    for eid in eids:
        t0 = time.perf_counter()
        result = service.score_appointment(eid)
        total_ms.append((time.perf_counter() - t0) * 1000)
        if result is None:
            events["skipped/invalid"] += 1
            continue
        events[result.event_type.value] += 1
        bands[f"{result.source.value}:{result.band.value}"] += 1
        if result.source.value == "model":
            model_ms.append(result.latency_ms)
    print(f"scored {len(eids)} appointments on {args.date} (scorer={settings.scorer})")
    print("events:", dict(events))
    print("bands:", dict(bands))
    if total_ms:
        q = statistics.quantiles(total_ms, n=20)
        print(f"end-to-end ms: median={statistics.median(total_ms):.2f} p95={q[18]:.2f} max={max(total_ms):.2f}")
    if model_ms:
        q = statistics.quantiles(model_ms, n=20)
        print(f"model call ms: median={statistics.median(model_ms):.2f} p95={q[18]:.2f} max={max(model_ms):.2f}")
    runtime.executor.shutdown(wait=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
