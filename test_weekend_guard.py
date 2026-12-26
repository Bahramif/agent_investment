"""
test_weekend_guard.py
=====================
Frank, Dec 26 2026: "Meridian daily recalibration shouldn't work during
weekends." Cloud Scheduler is Mon-Fri, but the endpoints themselves had
no top-level guard: a weekday holiday (Dec 25 2026, Christmas) still
fired both runs, and they evaluated/journaled hold decisions against a
closed market (only trading was gated).

Proves: _scheduled_skip_reason() skips weekends and market-closed
weekdays (fail-closed when the clock check errors), allows open-market
weekdays, and both scheduled endpoints return {"status": "skipped"}
without touching portfolios when skipped. Manual recalibration is
unchanged (its own market-open check in recalibrate_portfolio).

Run:  python test_weekend_guard.py
"""

from __future__ import annotations

from datetime import datetime, timezone

import test_proactive_recal as base  # stubs GCP, imports the real web_ui

web_ui = base.web_ui


def ok(msg): print(f"✓ {msg}")


SAT = datetime(2026, 12, 26, 20, 45, tzinfo=timezone.utc)   # Sat 15:45 ET
SUN = datetime(2026, 12, 27, 17, 30, tzinfo=timezone.utc)   # Sun 12:30 ET
FRI = datetime(2026, 12, 25, 20, 45, tzinfo=timezone.utc)   # Fri (Christmas) 15:45 ET
MON = datetime(2026, 12, 28, 20, 45, tzinfo=timezone.utc)   # Mon 15:45 ET


if __name__ == "__main__":
    # weekend: skipped even if the clock (wrongly) says open
    web_ui._market_open = lambda: True
    assert "weekend" in web_ui._scheduled_skip_reason(SAT)
    assert "weekend" in web_ui._scheduled_skip_reason(SUN)
    ok("Saturday and Sunday are skipped")

    # weekday holiday / closed market: skipped
    web_ui._market_open = lambda: False
    assert "market closed" in web_ui._scheduled_skip_reason(FRI)
    ok("weekday with market closed (holiday) is skipped")

    # clock check failure: fail closed
    def boom():
        raise ConnectionError("alpaca unreachable")
    web_ui._market_open = boom
    assert "could not verify" in web_ui._scheduled_skip_reason(MON)
    ok("unverifiable market hours fail closed")

    # open-market weekday: runs
    web_ui._market_open = lambda: True
    assert web_ui._scheduled_skip_reason(MON) is None
    ok("open-market weekday is allowed")

    # both endpoints return skipped and touch nothing when closed.
    # Token secret is stubbed to "stub" by the harness (see test_p0_3_auth).
    web_ui._market_open = lambda: False
    import portfolio_store
    portfolio_store.list_portfolios = lambda: (_ for _ in ()).throw(
        AssertionError("scheduled endpoint touched portfolios while skipped"))
    portfolio_store.list_due_portfolios = portfolio_store.list_portfolios
    c = web_ui.app.test_client()
    for path in ("/portfolios/recalibrate_due", "/portfolios/proactive_check"):
        r = c.post(path, headers={"X-Recalibrate-Token": "stub"})
        body = r.get_json()
        assert r.status_code == 200 and body["status"] == "skipped", (path, r.status_code, body)
        assert body["checked"] == 0 and body["results"] == []
    ok("both scheduled endpoints skip cleanly, no portfolio access")

    print("all weekend-guard tests passed")
