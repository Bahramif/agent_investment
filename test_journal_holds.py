"""Regression: ordinary proactive holds and vetoes are journaled.

Dec 21, 2026 live: 12:30 run held both portfolios and /learning stayed at
0 entries because only sell / hold-pending / awaiting-approval paths built
journal entries. Phase 1 spec: every hold/veto decision is journaled.
Also pins due logic: manual-only (rebalance_every_days=0,
next_rebalance_date=None) portfolios are never due.
Run: python test_journal_holds.py
"""
from datetime import date, datetime, timezone

import portfolio_store
from proactive_recal import ProactiveConfig, ProactiveDeps, run_proactive_check, _journal_for

TODAY = date(2026, 12, 21)
NOW = datetime(2026, 12, 21, 17, 30, tzinfo=timezone.utc)


def pf(**over):
    d = {"id": "p1", "name": "Tech", "sectors": ["tech_ai"], "status": "open",
         "capital": 10_000.0, "created_at": "2026-10-30T15:00:00+00:00",
         "cash_remaining": 1_000.0, "pending_order_ids": {},
         "holdings": {"AAA": {"shares": 100, "entry_price": 50.0, "cost": 5000.0,
                              "entry_date": "2026-10-30"},
                      "BBB": {"shares": 40, "entry_price": 100.0, "cost": 4000.0,
                              "entry_date": "2026-10-30"}},
         "rebalance_history": [], "rebalance_every_days": 0,
         "next_rebalance_date": None, "news_watch": True}
    d.update(over)
    return d


QUOTES = {"AAA": {"price": 50.0, "prev_close": 50.5},
          "BBB": {"price": 100.0, "prev_close": 99.0},
          "CCC": {"price": 25.0, "prev_close": 25.0},
          "SPY": {"price": 600.0, "prev_close": 598.0}}


def deps(news=None):
    return ProactiveDeps(
        quotes_fn=lambda syms: {s: QUOTES[s] for s in syms if s in QUOTES},
        news_fn=lambda s, days: (news or {}).get(s, []),
        recalibrate_fn=lambda pid, why, exits=(): {"orders": [], "errors": []},
        record_fn=lambda pid, e: None,
        client_fn=None, market_open_fn=lambda: True,
        pool_fn=lambda sectors: {})


# 1) quiet hold journals one hold entry per holding
r = run_proactive_check([pf()], ProactiveConfig(), deps(), NOW)[0]
assert r.action == "hold", r
assert [e["symbol"] for e in r.journal] == ["AAA", "BBB"], r.journal
assert all(e["action"] == "hold" and e["horizon_days"] == 20
           and "SPY" in e["predicted_outcome"] for e in r.journal), r.journal
print("ok quiet hold journaled per holding")

# 2) reviewed hold (headlines present, model unavailable -> fallback) journals
news = {"AAA": [{"headline": "AAA declares routine dividend", "source": "Reuters",
                 "url": "https://example.com/aaa-div",
                 "published_at": "2026-12-21T15:00:00+00:00"}]}
r = run_proactive_check([pf()], ProactiveConfig(), deps(news), NOW)[0]
assert r.action == "hold", r
assert r.journal and all(e["action"] == "hold" for e in r.journal), r.journal
print("ok reviewed hold journaled")

# 3) veto entries carry avoid semantics for grading
entries = _journal_for({"reason": "would sell, limit reached"}, ["AAA"],
                       {"AAA": {"weight": 0.5, "day_change": -0.03}}, "veto")
assert entries[0]["action"] == "veto"
assert "avoid" in entries[0]["predicted_outcome"]
print("ok veto journal semantics")

# 4) same symbol in two portfolios: one labelled record per portfolio,
#    counted once in calibration (Dec 22, 2026 AMAT appeared twice)
import learning
import phase1_wiring

other_pf = pf(id="p2", name="Other", holdings={
    "AAA": {"shares": 100, "entry_price": 50.0, "cost": 5000.0,
            "entry_date": "2026-10-30"},
    "CCC": {"shares": 80, "entry_price": 25.0, "cost": 2000.0,
            "entry_date": "2026-10-30"}})
results = run_proactive_check([pf(), other_pf], ProactiveConfig(), deps(), NOW)
assert [r.action for r in results] == ["hold", "hold"], results
assert [[e["symbol"] for e in r.journal] for r in results] == \
    [["AAA", "BBB"], ["AAA", "CCC"]], results


class FakeJournalStore:
    def __init__(self):
        self.journal = {}

    def record_journal_entries(self, entries):
        for e in entries:
            self.journal[e["id"]] = e
        return len(entries)

    def list_journal_entries(self, limit=1000):
        return sorted(self.journal.values(), key=lambda r: r.get("at", ""))

    def latest_post_mortem(self):
        return {}


store = FakeJournalStore()
for r in results:
    phase1_wiring.record_decisions(store, r.journal, r.portfolio_id, {},
                                   portfolio_name=r.name)
entries = store.list_journal_entries()
assert len(entries) == 4, entries
aaa = [e for e in entries if e["symbol"] == "AAA"]
assert len(aaa) == 2 and len({e["id"] for e in aaa}) == 2, aaa
assert {e["portfolio_name"] for e in aaa} == {"Tech", "Other"}, aaa
assert {e["portfolio_id"] for e in aaa} == {"p1", "p2"}, aaa
summary = phase1_wiring.learning_summary(store)
assert {e["portfolio_label"] for e in summary["recent"]
        if e["symbol"] == "AAA"} == {"Tech", "Other"}, summary["recent"]
# Entries recorded before portfolio_name existed resolve via the name map.
for e in entries:
    e["portfolio_name"] = None
summary = phase1_wiring.learning_summary(
    store, {"p1": "Tech", "p2": "Other"})
assert {e["portfolio_label"] for e in summary["recent"]
        if e["symbol"] == "AAA"} == {"Tech", "Other"}, summary["recent"]
for e in entries:  # grade them all identically, as live grading would
    e["grades"] = {"20": {"horizon_days": 20, "outcome": "correct",
                          "signed_excess": 0.01, "brier": None}}
cal = learning.calibration(entries)
assert cal["n_entries"] == 4 and cal["n_graded"] == 3, cal
assert cal["n_duplicates_collapsed"] == 1, cal
print("ok cross-portfolio symbol: two labelled records, one calibration sample")

# 5) due logic: manual-only never due; past date due; future not due
class FakeCol:
    def stream(self):
        docs = [pf(id="manual"),
                pf(id="due", rebalance_every_days=21, next_rebalance_date="2026-12-21"),
                pf(id="future", rebalance_every_days=21, next_rebalance_date="2027-01-11"),
                pf(id="closed", status="closed", next_rebalance_date="2026-12-01")]
        for d in docs:
            yield type("S", (), {"id": d["id"], "to_dict": lambda s, d=d: dict(d)})()

portfolio_store._client = type("C", (), {"collection": lambda s, n: FakeCol()})()
due = portfolio_store.list_due_portfolios(as_of="2026-12-21")
assert [p["id"] for p in due] == ["due"], due
print("ok due logic: manual-only/future/closed excluded, due included")
print("ALL PASS")
