"""
scheduler_health.py — Phase 0: a silent stop must be impossible.

Every scheduled run logs started/finished/skipped/source-stale
(portfolio_store.record_run_log). This module's pure check compares the
last finished run of each job against its expected weekday cadence and
flags a missed run, so /healthz (and Frank) can see it within the next
run window instead of discovering weeks later that nothing was watched.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

# job -> (hour ET, minute ET) it is expected to have run by, weekdays
EXPECTED = {
    "meridian-daily-recalibrate": (10, 30),
    "meridian-proactive-recal": (12, 30),
}
GRACE_HOURS = 26          # a weekday run is "missed" if none finished in this window


def missed_runs(run_log: List[Dict[str, Any]], now: Optional[datetime] = None) -> List[str]:
    """Jobs with no finished run in the grace window (weekends exempt:
    on Sat/Sun/Mon-morning the last weekday run is legitimately older)."""
    now = now or datetime.now(timezone.utc)
    if now.weekday() >= 5:
        return []
    cutoff = now - timedelta(hours=GRACE_HOURS if now.weekday() else 72)
    missed = []
    for job in EXPECTED:
        finished = [r for r in run_log or []
                    if r.get("job") == job and r.get("status") in ("finished", "skipped")]
        last = max((r.get("at") or "" for r in finished), default="")
        if not last or last < cutoff.isoformat():
            missed.append(job)
    return missed


def health(run_log: List[Dict[str, Any]], now: Optional[datetime] = None) -> Dict[str, Any]:
    missed = missed_runs(run_log, now)
    return {"ok": not missed, "missed": missed,
            "last_runs": (run_log or [])[-10:]}
