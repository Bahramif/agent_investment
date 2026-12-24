"""
test_daily_updates.py
=====================
Acceptance tests for the daily decisions table (Frank, Dec 24, 2026):
every scheduled run posts one row per portfolio, including hold days,
backfilled from existing records (Dec 21-23, 2026 shape), with no
duplicate row per run/portfolio.

Run:  python test_daily_updates.py
"""

from daily_updates import build_daily_updates, build_recalibration_history


def portfolio(**over):
    p = {"id": "p1", "name": "Oct 30- AI+Industry", "status": "open",
         "created_at": "2026-10-30T15:00:00+00:00", "closed_at": None,
         "next_rebalance_date": None,          # manual cadence
         "holdings": {"AMAT": {"shares": 3}, "CSX": {"shares": 10}},
         "proactive_checks": [], "rebalance_history": []}
    p.update(over)
    return p


def check(date, action="hold", reason="no material news on any holding"):
    return {"at": f"{date}T17:30:52+00:00", "action": action, "reason": reason,
            "source": "claude", "triggers": [],
            "coverage": {"holdings": 6, "sector_stocks": 40,
                         "with_news": 2, "big_movers": 0},
            "review": {"model": "gemini-4-neon", "confidences": {"AMAT": 0.8}}}


def journal(date, action, symbol, thesis="thesis", grades=None, pid="p1"):
    return {"at": f"{date}T17:31:00+00:00", "action": action, "symbol": symbol,
            "thesis": thesis, "portfolio_id": pid, "grades": grades or {}}


RUN_LOG = [
    {"job": "meridian-daily-recalibrate", "status": "skipped",
     "at": "2026-12-21T20:45:48+00:00",
     "detail": "checked 0 due portfolio(s)"},
    {"job": "meridian-daily-recalibrate", "status": "skipped",
     "at": "2026-12-22T20:45:07+00:00",
     "detail": "checked 0 due portfolio(s); sweeps executed 0/2; "
               "journal entries 12, graded 0"},
    {"job": "meridian-daily-recalibrate", "status": "finished",
     "at": "2026-12-23T20:45:37+00:00",
     "detail": "checked 0 due portfolio(s); sweeps executed 0/2; "
               "journal entries 24, graded 12"},
    {"job": "meridian-proactive-recal", "status": "finished",
     "at": "2026-12-23T17:32:32+00:00", "detail": "checked 2 portfolio(s); actions: hold"},
]


def test_hold_days_backfill_dec21_23():
    """The exact Dec 21-23 shape: mid-day holds, manual cadence, a
    Dec 21 SGOV sweep, journal holds from Dec 22, grading Dec 23.
    Every day must show BOTH runs with a decision + summary."""
    p = portfolio(
        proactive_checks=[check("2026-12-21"), check("2026-12-22"),
                          check("2026-12-23")],
        rebalance_history=[{"date": "2026-12-21", "at": "2026-12-21T20:45:10+00:00",
                            "trigger": "cash-sweep",
                            "reason": "Phase 1 cash-sweep: BUY 23 SGOV",
                            "orders": [{"symbol": "SGOV", "side": "BUY", "qty": 23}]}])
    entries = (
        [journal("2026-12-21", "buy", "SGOV", "idle cash above reserve swept")]
        + [journal("2026-12-22", "hold", s, grades={"1": {"outcome": "correct"}})
           for s in ("AMAT", "CSX", "EXPD", "LRCX", "STX", "WDC")]
        + [journal("2026-12-23", "hold", s)
           for s in ("AMAT", "CSX", "EXPD", "LRCX", "STX", "WDC")]
        # same symbol, other portfolio: must not leak into p1's rows
        + [journal("2026-12-22", "hold", "AMAT", pid="p2")])
    rows = build_daily_updates(p, entries, RUN_LOG)
    by = {(r["date"], r["run"]): r for r in rows}
    assert len(rows) == 6, rows                      # 3 days x 2 runs, no dupes
    for d in ("2026-12-21", "2026-12-22", "2026-12-23"):
        mid = by[(d, "12:30 news/dip check")]
        assert mid["decision"] == "Hold" and "no material news" in mid["summary"]
        assert "Checked 6 holdings" in mid["summary"], mid
        close = by[(d, "15:45 recalibration check")]
        assert close["summary"], close
    assert by[("2026-12-21", "15:45 recalibration check")]["decision"] == "Hold + cash sweep"
    assert "BUY 23 SGOV" in by[("2026-12-21", "15:45 recalibration check")]["summary"]
    assert by[("2026-12-22", "15:45 recalibration check")]["decision"] == "Hold"
    assert "manual cadence" in by[("2026-12-22", "15:45 recalibration check")]["summary"]
    assert "graded 12" in by[("2026-12-23", "15:45 recalibration check")]["summary"]
    # journal folded into the mid-day row, grading status visible
    assert by[("2026-12-22", "12:30 news/dip check")]["journal_status"] == \
        "journaled 6 decisions · graded 6/6 (T+1)"
    assert by[("2026-12-23", "12:30 news/dip check")]["journal_status"] == \
        "journaled 6 decisions · awaiting grading"
    assert rows[0]["date"] == "2026-12-23", "newest first"
    print("✓ Dec 21-23 hold days backfill: both runs, decisions, summaries, grading")


def test_recorded_close_row_wins_over_run_log():
    p = portfolio(daily_updates=[{"at": "2026-12-24T20:45:00+00:00",
                                  "decision": "Hold",
                                  "summary": "Not due (manual cadence); positions held. "
                                             "Cash sweep: idle cash within reserve."}])
    rows = build_daily_updates(p, [], RUN_LOG + [
        {"job": "meridian-daily-recalibrate", "status": "skipped",
         "at": "2026-12-24T20:45:05+00:00", "detail": "checked 0 due portfolio(s)"}])
    dec24 = [r for r in rows if r["date"] == "2026-12-24"]
    assert len(dec24) == 1 and "within reserve" in dec24[0]["summary"], dec24
    print("✓ recorded close decision renders once; run log does not duplicate it")


def test_recalibration_merges_into_its_run():
    p = portfolio(
        proactive_checks=[check("2026-12-22", action="recalibrated",
                                reason="thesis-breaking news on AMAT")],
        rebalance_history=[
            {"date": "2026-12-22", "at": "2026-12-22T17:32:00+00:00",
             "trigger": "proactive", "reason": "thesis-breaking news on AMAT",
             "orders": [{"symbol": "AMAT", "side": "SELL", "qty": 3},
                        {"symbol": "KLAC", "side": "BUY", "qty": 2}]},
            {"date": "2026-12-23", "at": "2026-12-23T20:45:00+00:00",
             "trigger": "scheduled", "reason": "regular schedule",
             "orders": [{"symbol": "CSX", "side": "SELL", "qty": 5}]}])
    entries = [journal("2026-12-22", "sell", "AMAT"),
               journal("2026-12-22", "buy", "KLAC"),
               journal("2026-12-23", "sell", "CSX")]
    rows = build_daily_updates(p, entries, RUN_LOG)
    dec22 = [r for r in rows if r["date"] == "2026-12-22"]
    assert len(dec22) == 2, dec22                    # mid-day + close, no third row
    mid = [r for r in dec22 if r["run"].startswith("12:30")][0]
    assert mid["decision"] == "Recalibrated" and "SELL 3 AMAT" in mid["summary"]
    dec23_close = [r for r in rows if r["date"] == "2026-12-23"
                   and r["run"].startswith("15:45")][0]
    assert dec23_close["decision"] == "Recalibrated"
    assert "SELL 5 CSX" in dec23_close["summary"]
    print("✓ recalibrations merge into their run row; orders shown, no duplicates")


def test_approval_and_journal_only_days():
    p = portfolio(proactive_checks=[
        check("2026-12-22", action="flagged",
              reason="awaiting Frank's approval: AMAT")])
    entries = [journal("2026-12-22", "awaiting_approval", "AMAT"),
               journal("2026-12-23", "dip_pass", "NVDA", "drop not deep enough"),
               journal("2026-12-23", "hold", "AMAT", "quiet day")]
    rows = build_daily_updates(p, entries, [])
    dec22 = [r for r in rows if r["date"] == "2026-12-22"]
    assert len(dec22) == 1 and dec22[0]["decision"] == "Flagged — no trade"
    dec23 = {(r["decision"]) for r in rows if r["date"] == "2026-12-23"}
    assert dec23 == {"Dip pass", "Hold"}, dec23
    # flagged then approved same run: ONE row, latest decision, both reasons
    p2 = portfolio(proactive_checks=[
        check("2026-12-22", action="flagged", reason="SEC probe; awaiting approval: AMAT"),
        check("2026-12-22", action="approved", reason="Approved by Frank: sell AMAT")])
    rows2 = build_daily_updates(p2, [], [])
    assert len(rows2) == 1 and rows2[0]["decision"] == "Approved sale", rows2
    assert "SEC probe" in rows2[0]["summary"] and "Approved by Frank" in rows2[0]["summary"]
    print("✓ approvals/vetoes/dip passes surface; journal-only days still post")


def test_no_rows_before_creation_or_after_close():
    p = portfolio(created_at="2026-12-22T15:00:00+00:00",
                  closed_at="2026-12-22T21:00:00+00:00", status="closed")
    rows = build_daily_updates(p, [], RUN_LOG)
    assert [r["date"] for r in rows] == ["2026-12-22"], rows
    assert build_daily_updates(portfolio(), [], []) == []
    print("✓ run-log backfill respects portfolio lifetime; empty stays empty")


def test_recalibration_history_contains_daily_updates():
    """Frank, Dec 24: the Recalibration history contains the daily
    updates — ONE unified table. Dec 21-23 hold/sweep rows sit in the
    history with the sweep event detail attached; a recalibration
    event merges into its run row (not a second row); an event older
    than the daily window still appears."""
    from holdings_timeline import build_timeline
    p = portfolio(
        proactive_checks=[check("2026-12-21"), check("2026-12-22"),
                          check("2026-12-23")],
        holdings={"AMAT": {"shares": 3}, "CSX": {"shares": 10},
                  "SGOV": {"shares": 23}},
        rebalance_history=[
            {"date": "2026-11-02", "at": "2026-11-02T20:45:00+00:00",
             "trigger": "scheduled", "reason": "regular schedule",
             "portfolio_value_before": 9800.0,
             "orders": [{"symbol": "CSX", "side": "BUY", "qty": 2,
                         "result": "FILLED"}]},
            {"date": "2026-12-21", "at": "2026-12-21T20:45:10+00:00",
             "trigger": "cash-sweep",
             "reason": "Phase 1 cash-sweep: BUY 23 SGOV",
             "orders": [{"symbol": "SGOV", "side": "BUY", "qty": 23,
                         "result": "FILLED"}]}])
    events = build_timeline(p)["events"]
    rows = build_recalibration_history(p, [], RUN_LOG, events, limit=6)
    by = {(r["date"], r["run"]): r for r in rows}
    for d in ("2026-12-21", "2026-12-22", "2026-12-23"):
        assert by[(d, "12:30 news/dip check")]["decision"] == "Hold"
        assert by[(d, "15:45 recalibration check")]["summary"]
    sweep = by[("2026-12-21", "15:45 recalibration check")]
    assert sweep["decision"] == "Hold + cash sweep"
    assert sweep["event"] is not None
    assert sweep["event"]["entered"] == ["SGOV"], sweep["event"]
    # exactly one row carries the sweep event — no duplicate table row
    assert sum(1 for r in rows if r.get("event") is sweep["event"]) == 1
    # older recalibration beyond the daily limit is kept as its own row
    old = by[("2026-11-02", "15:45 recalibration check")]
    assert old["decision"] == "Recalibrated" and old["event"] is not None
    assert old["event"]["value_before"] == 9800.0
    assert len(rows) == 7, rows          # 6 daily rows + 1 old event
    assert rows[0]["date"] == "2026-12-23" and rows[-1]["date"] == "2026-11-02"
    print("✓ Recalibration history = daily updates + events, one table, no dupes")


if __name__ == "__main__":
    test_hold_days_backfill_dec21_23()
    test_recorded_close_row_wins_over_run_log()
    test_recalibration_merges_into_its_run()
    test_approval_and_journal_only_days()
    test_no_rows_before_creation_or_after_close()
    test_recalibration_history_contains_daily_updates()
    print("ALL DAILY-UPDATE TESTS PASS")
