"""
daily_updates.py
================
One readable row per scheduled run per portfolio — including the days
Meridian decides to HOLD.

Why this exists (Frank, Dec 24, 2026): "Why Meridian didn't post his
daily update in the table even when it decides to hold — I should be
able to see the decision and a brief update summary."

Root cause it fixes: there was no single daily table. The mid-day
news-watch table existed but was buried below the recalibration
history and only covered the 12:30 check; the 15:45 recalibrate_due
run recorded NO per-portfolio decision at all (only an aggregate
/health run-log line), so a not-due hold, a no-op sweep and the day's
grading were invisible on the portfolio page; and journal holds were
per-symbol rows on /learning only. A hold day therefore looked like
nothing had run.

This module is pure aggregation over records that already exist, so
past days backfill with no migration:
  * portfolio["proactive_checks"]  — 12:30 news/dip decisions (holds
    included, recorded since the news watch shipped);
  * portfolio["daily_updates"]     — 15:45 close decisions recorded by
    recalibrate_due from this change onward;
  * portfolio["rebalance_history"] — recalibrations + executed sweeps;
  * decision-journal entries       — per-symbol holds/buys/sells/
    vetoes/approvals with grading status, folded into the run row
    they belong to instead of one row per symbol;
  * the scheduler run log          — synthesises the 15:45 row for
    days before daily_updates recording existed (Dec 21-23, 2026).

Dedupe: one row per (date, run) per portfolio. A recalibration the
mid-day check triggered merges into the mid-day row; an executed
sweep merges into the close row; journal entries never create a
second row for a run that already has one. The same symbol held in
two portfolios is two portfolios' rows, never a duplicate (the
PR #32 labelling direction).

Frank, later Dec 24, 2026: "The Recalibration history should contain
those update" — so these rows ARE the portfolio page's Recalibration
history (one unified table, not a separate daily table beside it).
build_recalibration_history() attaches each recalibration event's
detail (what changed / why / reviewer / value before, from
holdings_timeline) to the run row it merged into, and keeps any
event too old for the daily-row limit as its own history row, so
unifying the tables loses no recalibration record.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

SWEEP_VEHICLES = ("SGOV", "BIL")

_DECISION_LABEL = {
    "hold": "Hold",
    "hold_pending_corroboration": "Hold — pending corroboration",
    "recalibrated": "Recalibrated",
    "flagged": "Flagged — no trade",
    "skipped": "Skipped",
    "error": "Error",
    "approved": "Approved sale",
    "awaiting_approval": "Awaiting your approval",
    "veto": "Vetoed — no trade",
    "buy": "Buy",
    "sell": "Sell",
    "dip_buy": "Dip buy",
    "dip_pass": "Dip pass",
    "dip_veto": "Dip veto",
    "event_recalibration": "Event recalibration",
    "event_recalibration_pass": "Event check — pass",
}


def _date_of(value: Any) -> str:
    return str(value or "")[:10]


def _first_sentence(text: Any, limit: int = 220) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(s) > limit:
        s = s[: limit - 1].rsplit(" ", 1)[0].rstrip(",;:—-") + "…"
    return s


def _journal_status(entries: Sequence[Dict[str, Any]]) -> str:
    """'journaled 6 decisions · graded 6/6 (T+1)' — grading visibility."""
    if not entries:
        return ""
    graded = [e for e in entries if e.get("grades")]
    horizons = sorted({int(h) for e in graded for h in (e.get("grades") or {})
                       if str(h).isdigit()})
    out = f"journaled {len(entries)} decision{'s' if len(entries) != 1 else ''}"
    if graded:
        out += f" · graded {len(graded)}/{len(entries)}"
        if horizons:
            out += " (" + "/".join(f"T+{h}" for h in horizons) + ")"
    else:
        out += " · awaiting grading"
    return out


def _symbols(entries: Sequence[Dict[str, Any]]) -> List[str]:
    return sorted({str(e["symbol"]) for e in entries if e.get("symbol")})


def _row(date: str, at: str, run: str, decision: str, summary: str,
         journal: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    return {"date": date, "at": at or date, "run": run, "decision": decision,
            "summary": _first_sentence(summary, 320),
            "symbols": _symbols(journal),
            "journal_status": _journal_status(journal), "citations": {},
            "confidences": {}, "model": "", "event": None,
            "_journal": list(journal)}


def _orders_summary(orders: Sequence[Dict[str, Any]]) -> str:
    parts = []
    for o in orders or []:
        side = str(o.get("side", "")).upper()
        if side in ("BUY", "SELL") and o.get("symbol"):
            qty = o.get("qty")
            parts.append(f"{side} {qty:g} {o['symbol']}" if isinstance(qty, (int, float))
                         else f"{side} {o['symbol']}")
    return ", ".join(parts)


def build_daily_updates(portfolio: Dict[str, Any],
                        journal_entries: Sequence[Dict[str, Any]] = (),
                        run_log: Sequence[Dict[str, Any]] = (),
                        limit: int = 30) -> List[Dict[str, Any]]:
    """Newest-first daily decision rows for ONE portfolio (see module
    docstring). Pure: no I/O, inputs not mutated."""
    p = portfolio or {}
    pid = p.get("id")
    journal = [e for e in (journal_entries or [])
               if pid and e.get("portfolio_id") == pid]
    by_date: Dict[str, List[Dict[str, Any]]] = {}
    for e in journal:
        by_date.setdefault(_date_of(e.get("at") or e.get("entry_date")), []).append(e)

    rows: Dict[Any, Dict[str, Any]] = {}
    claimed: set = set()          # journal entry ids folded into a run row

    def claim(row: Dict[str, Any], entries: Sequence[Dict[str, Any]]) -> None:
        fresh = [e for e in entries if id(e) not in claimed]
        claimed.update(id(e) for e in fresh)
        row["_journal"].extend(fresh)
        row["symbols"] = _symbols(row["_journal"])
        row["journal_status"] = _journal_status(row["_journal"])

    # --- 12:30 mid-day news/dip checks (holds included) -------------------
    for c in p.get("proactive_checks") or []:
        date = _date_of(c.get("at"))
        if not date:
            continue
        action = str(c.get("action") or "hold")
        cov = c.get("coverage") or {}
        checked = ""
        if cov:
            checked = (f" Checked {cov.get('holdings', 0)} holdings + "
                       f"{cov.get('sector_stocks', 0)} sector stocks "
                       f"({cov.get('with_news', 0)} with news"
                       + (f", {cov['big_movers']} big movers" if cov.get("big_movers") else "")
                       + ").")
        trig = "; ".join(c.get("triggers") or [])
        summary = str(c.get("reason") or "") + checked + (f" Signals: {trig}." if trig else "")
        row = _row(date, str(c.get("at") or date), "12:30 news/dip check",
                   _DECISION_LABEL.get(action, action.replace("_", " ").title()),
                   summary)
        review = c.get("review") or {}
        row["citations"] = review.get("citations") or {}
        row["confidences"] = review.get("confidences") or {}
        row["model"] = review.get("model") or (c.get("source") if c.get("source") not in ("rules", "fallback") else "backup rule" if c.get("source") == "fallback" else "")
        existing = rows.get((date, "midday"))
        if existing is None:
            rows[(date, "midday")] = row
        else:
            # Same run, later decision (e.g. flagged awaiting approval,
            # then approved): one row, latest decision, both summaries.
            existing["decision"] = row["decision"]
            existing["at"] = row["at"]
            if row["summary"] and row["summary"] not in existing["summary"]:
                existing["summary"] = _first_sentence(
                    existing["summary"] + " " + row["summary"], 420)
            for field in ("citations", "confidences", "model"):
                if row[field]:
                    existing[field] = row[field]
            row = existing
        # Fold that day's journal into the run row — except an executed
        # sweep, which belongs to the 15:45 close row.
        claim(row, [e for e in by_date.get(date, [])
                    if not (e.get("symbol") in SWEEP_VEHICLES
                            and e.get("action") in ("buy", "sell"))])

    # --- 15:45 close decisions recorded from this change onward ----------
    for u in p.get("daily_updates") or []:
        date = _date_of(u.get("at") or u.get("date"))
        if not date:
            continue
        rows[(date, "close")] = _row(
            date, str(u.get("at") or date), "15:45 recalibration check",
            str(u.get("decision") or "Hold"), str(u.get("summary") or ""))

    # --- recalibration / sweep history merges into its run row -----------
    for ev in p.get("rebalance_history") or []:
        date = _date_of(ev.get("date") or ev.get("at"))
        if not date:
            continue
        trigger = str(ev.get("trigger") or "")
        orders = _orders_summary(ev.get("orders") or [])
        reason = str(ev.get("reason") or "")
        if trigger == "cash-sweep":
            key, run = (date, "close"), "15:45 recalibration check"
            decision, extra = "Hold + cash sweep", f"Sweep: {orders}. {reason}"
        elif trigger == "proactive":
            key, run = (date, "midday"), "12:30 news/dip check"
            decision, extra = "Recalibrated", f"Orders: {orders}." if orders else ""
        elif trigger == "scheduled":
            key, run = (date, "close"), "15:45 recalibration check"
            decision, extra = "Recalibrated", f"Orders: {orders}. {reason}" if orders else reason
        elif trigger.startswith("event"):
            key, run = (date, f"event-{ev.get('at') or date}"), "Event recalibration"
            decision, extra = "Recalibrated", f"Orders: {orders}. {reason}" if orders else reason
        else:                                   # manual / dip-buy / other
            key = (date, f"{trigger or 'manual'}-{ev.get('at') or date}")
            run = {"manual": "Manual recalibration",
                   "dip-buy": "Dip scanner"}.get(trigger, "Recalibration")
            decision = "Dip buy" if trigger == "dip-buy" else "Recalibrated"
            extra = f"Orders: {orders}. {reason}" if orders else reason
        row = rows.get(key)
        if row is None:
            row = _row(date, str(ev.get("at") or date), run, decision, extra)
            rows[key] = row
        else:
            if decision not in ("Hold + cash sweep",) or row["decision"] == "Hold":
                row["decision"] = decision
            if extra and extra not in row["summary"]:
                row["summary"] = _first_sentence(
                    (row["summary"] + " " + extra).strip(), 420)
        claim(row, [e for e in by_date.get(date, [])
                    if e.get("action") in ("buy", "sell", "veto", "dip_buy")])

    # --- backfill the 15:45 row from the scheduler run log ---------------
    created = _date_of(p.get("created_at"))
    closed = _date_of(p.get("closed_at"))
    for r in run_log or []:
        if r.get("job") != "meridian-daily-recalibrate":
            continue
        if r.get("status") not in ("finished", "skipped"):
            continue
        date = _date_of(r.get("at"))
        if not date or (date, "close") in rows:
            continue
        if created and date < created:
            continue
        if closed and date > closed:
            continue
        detail = str(r.get("detail") or "")
        if re.search(r"checked [1-9]\d* due", detail):
            why = "checked at the close (see recalibration history for any orders)"
        elif p.get("next_rebalance_date"):
            why = f"not due (next scheduled {p['next_rebalance_date']})"
        else:
            why = "not due (manual cadence; event triggers still apply)"
        summary = (f"Recalibration check ran; this portfolio was {why}, "
                   f"so positions were held. Run detail: {detail}." if detail
                   else f"Recalibration check ran; this portfolio was {why}, "
                        "so positions were held.")
        rows[(date, "close")] = _row(date, str(r.get("at") or date),
                                     "15:45 recalibration check", "Hold", summary)

    # --- journal-only days (watch off, approvals, dip/event passes) ------
    for date, entries in sorted(by_date.items()):
        leftover = [e for e in entries if id(e) not in claimed]
        if not leftover or not date:
            continue
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for e in leftover:
            action = str(e.get("action") or "")
            if e.get("symbol") in SWEEP_VEHICLES and action in ("buy", "sell"):
                cat = "close"
            elif action.startswith("hold"):
                cat = "hold"
            elif action in ("buy", "sell", "veto"):
                cat = "recalibration"
            else:
                cat = action or "decision"
            groups.setdefault(cat, []).append(e)
        for cat, group in groups.items():
            if cat == "close" and (date, "close") in rows:
                claim(rows[(date, "close")], group)
                continue
            if cat == "hold" and (date, "midday") in rows:
                claim(rows[(date, "midday")], group)
                continue
            thesis = next((str(e.get("thesis")) for e in group if e.get("thesis")), "")
            if cat == "hold":
                decision, run = "Hold", "Daily check"
                summary = thesis or "Positions held; no trade triggered."
            elif cat == "close":
                decision, run = "Hold + cash sweep", "15:45 recalibration check"
                summary = thesis or "Idle cash swept to T-bill ETF."
            elif cat == "recalibration":
                decision, run = "Recalibrated", "Recalibration"
                summary = thesis
            else:
                decision = _DECISION_LABEL.get(cat, cat.replace("_", " ").title())
                run = "Daily check"
                summary = thesis
            row = _row(date, str(group[0].get("at") or date), run, decision,
                       summary, group)
            rows[(date, f"journal-{cat}")] = row
            claimed.update(id(e) for e in group)

    out = sorted(rows.values(), key=lambda r: (r["at"], r["run"]), reverse=True)
    for r in out:
        r.pop("_journal", None)
    return out[:limit] if limit else out


def _event_run_label(ev: Dict[str, Any]) -> str:
    """Run label a timeline event's row carries in the unified history.
    Must mirror the rebalance_history merge in build_daily_updates."""
    trigger = str(ev.get("trigger") or "")
    if trigger == "cash-sweep" or trigger == "scheduled":
        return "15:45 recalibration check"
    if trigger == "proactive":
        return "12:30 news/dip check"
    if trigger.startswith("event"):
        return "Event recalibration"
    return {"manual": "Manual recalibration",
            "dip-buy": "Dip scanner"}.get(trigger, "Recalibration")


def build_recalibration_history(portfolio: Dict[str, Any],
                                journal_entries: Sequence[Dict[str, Any]] = (),
                                run_log: Sequence[Dict[str, Any]] = (),
                                timeline_events: Sequence[Dict[str, Any]] = (),
                                limit: int = 60) -> List[Dict[str, Any]]:
    """The ONE Recalibration history table: daily decision updates
    (12:30 + 15:45, holds included) unified with recalibration
    events. Each timeline event attaches to the run row it merged
    into (matched by timestamp, else date+run, each event consumed
    once); an event with no row in the daily window (older than
    `limit`) becomes its own row so no recalibration is dropped.
    Newest first. Pure: inputs not mutated (rows are fresh dicts;
    event dicts are referenced, not modified)."""
    rows = build_daily_updates(portfolio, journal_entries, run_log,
                               limit=limit)
    unmatched = []
    for ev in timeline_events or []:
        date = _date_of(ev.get("date") or ev.get("at"))
        if not date:
            continue
        run = _event_run_label(ev)
        candidates = [r for r in rows
                      if r["date"] == date and r["run"] == run
                      and r.get("event") is None]
        target = next((r for r in candidates
                       if ev.get("at") and r["at"] == ev["at"]), None)
        if target is None and candidates:
            # Same date+run, timestamps may differ by seconds between
            # the check record and the rebalance record: take the
            # candidate closest in time (string compare is fine for
            # ISO timestamps on the same date).
            at = str(ev.get("at") or date)
            target = min(candidates,
                         key=lambda r: abs(len(r["at"]) - len(at))
                         + sum(1 for a, b in zip(r["at"], at) if a != b))
        if target is not None:
            target["event"] = ev
            why = str(ev.get("why_short") or "")
            if why and why not in target["summary"]:
                target["summary"] = _first_sentence(
                    (why + " " + target["summary"]).strip(), 420)
        else:
            unmatched.append(ev)
    for ev in unmatched:
        date = _date_of(ev.get("date") or ev.get("at"))
        trigger = str(ev.get("trigger") or "")
        decision = ("Hold + cash sweep" if trigger == "cash-sweep"
                    else "Dip buy" if trigger == "dip-buy"
                    else "Recalibrated")
        orders = _orders_summary(ev.get("orders") or [])
        summary = str(ev.get("why_short") or "")
        if orders:
            summary = (summary + f" Orders: {orders}.").strip()
        row = _row(date, str(ev.get("at") or date), _event_run_label(ev),
                   decision, summary)
        row.pop("_journal", None)
        row["event"] = ev
        rows.append(row)
    rows.sort(key=lambda r: (r["at"], r["run"]), reverse=True)
    return rows
