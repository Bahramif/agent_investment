"""Phase 1 integration acceptance tests (offline, fakes only)."""
from datetime import date, timedelta

import phase1_wiring as w
from evidence import journal_entry


class FakeStore:
    def __init__(self):
        self.journal = {}
        self.post = {}

    def record_journal_entries(self, entries):
        for e in entries:
            self.journal[e["id"]] = e
        return len(entries)

    def list_journal_entries(self, limit=1000):
        return sorted(self.journal.values(), key=lambda r: r.get("at", ""))

    def update_journal_grades(self, entries):
        n = 0
        for e in entries:
            if e.get("grades"):
                self.journal[e["id"]].update(grades=e["grades"],
                                              mistake_class=e.get("mistake_class"))
                n += 1
        return n

    def save_post_mortem(self, week, report):
        self.post[week] = report

    def latest_post_mortem(self):
        return self.post[sorted(self.post)[-1]] if self.post else {}


def closes_series(start, prices):
    return {start + timedelta(days=i): p for i, p in enumerate(prices)}


# 1) journal plan + record + grade + calibration + Friday post-mortem
store = FakeStore()
plan = [{"symbol": "NVDA", "side": "BUY", "qty": 10, "price": 100.0},
        {"symbol": "TSLA", "side": "SELL", "qty": 5, "price": 200.0},
        {"symbol": "AMD", "side": "BUY", "qty": 3, "price": 50.0}]
entries = w.journal_for_plan(plan, {"NVDA": 0.1, "AMD": 0.02}, {},
                             {"vetoed": {"AMD": "red flag"}, "model": "gemini-4-neon",
                              "tier": "high"}, 100_000, "scheduled")
assert [e["action"] for e in entries] == ["buy", "sell", "veto"], entries
# backdate entries so horizons mature
for e in entries:
    e["at"] = "2026-09-01T20:00:00+00:00"
    e["confidence"] = 0.7
assert w.record_decisions(store, entries, "p1", {"NVDA": 100, "TSLA": 200, "AMD": 50}) == 3
start = date(2026, 9, 1)
hist = {
    "NVDA": closes_series(start, [100 + i for i in range(70)]),      # rises
    "TSLA": closes_series(start, [200 - i for i in range(70)]),      # falls (sell correct)
    "AMD": closes_series(start, [50 + i * 0.5 for i in range(70)]),  # rises (veto missed gain)
    "SPY": closes_series(start, [500 + i * 0.2 for i in range(70)]),
}
friday = date(2026, 12, 18)
assert friday.weekday() == 4
res = w.grade_and_store(store, lambda syms, s: {k: hist[k] for k in syms},
                        today=friday, llm_call=lambda prompt: "fake narrative")
assert res["graded"] == 3 and res["post_mortem"], res
graded = {e["symbol"]: e for e in store.list_journal_entries()}
assert graded["NVDA"]["grades"]["20"]["outcome"] == "correct", graded["NVDA"]
assert graded["TSLA"]["grades"]["20"]["outcome"] == "correct", graded["TSLA"]
assert store.latest_post_mortem()["narrative"]  # template (no decisions that week)
assert w.memory_lines(store, symbol="NVDA"), "Tier A memory should surface NVDA"
print("ok journal/grading/calibration/post-mortem/memory")

# 2) dip scan piggyback: broad selloff, quality name, execution + journal
store2 = FakeStore()
portfolio = {"id": "p1", "status": "open", "holdings": {}, "cash_remaining": 50000}
quotes = {"SPY": {"price": 490, "prev_close": 500},          # -2%
          "NVDA": {"price": 92, "prev_close": 100}}          # -8%
closes = {"NVDA": closes_series(date(2025, 9, 1),
                               [50 + i * 0.2 for i in range(300)])}
executed = []
w.sources.edgar_articles = lambda sym, days=7: []   # offline: no live EDGAR
w.sources.gdelt_articles = lambda sym, days=7: []
res = w.run_dip_scan(
    store2, portfolio, quotes_fn=lambda syms: quotes,
    closes_fn=lambda syms, s: closes,
    headlines_fn=lambda syms, d: {s: [] for s in syms},
    quality={"NVDA": 0.95}, watchlist=["NVDA"], portfolio_value=100_000,
    execute_fn=lambda p, d: executed.append(d["symbol"]) or {"symbol": d["symbol"]},
    today=date(2026, 12, 21))
# enrichment hits EDGAR/GDELT only for symbols with articles; NVDA has none,
# but EDGAR leg runs — offline it must fail-isolate to [] (no network in CI
# may still resolve; either way decision must be journaled)
assert res["decisions"], res
assert store2.list_journal_entries(), "dip decision journaled"
print("ok dip scan:", res["decisions"])

# market up -> scanner idle, no journal spam
res = w.run_dip_scan(store2, portfolio,
                     quotes_fn=lambda syms: {"SPY": {"price": 510, "prev_close": 500}},
                     closes_fn=lambda s, d: {}, headlines_fn=lambda s, d: {},
                     quality={}, watchlist=["NVDA"], portfolio_value=100_000)
assert res["scanned"] == 0 and "idle" in res["note"]
print("ok dip scanner idle when market up")

# 3) sweep plan/status through wiring
p = {"holdings": {"SGOV": {"shares": 10}}, "cash_remaining": 20000}
plan = w.sweep_plan(p, 100_000, 100.0)
assert plan["action"] == "buy" and plan["shares"] > 0, plan
status = w.sweep_status(p, 100_000, 100.0)
assert "SGOV" in status["reason"], status
print("ok sweep plan/status:", plan["action"], plan["shares"])

# 4) equal-weight history math
ew = w.equal_weight_history({"A": [("2026-01-01", 100), ("2026-01-02", 110)],
                             "B": [("2026-01-01", 50), ("2026-01-02", 45)]},
                            ["A", "B"])
assert ew[0][1] == 100.0 and abs(ew[1][1] - 100.0) < 1e-9, ew
print("ok equal-weight history")

print("ALL PHASE1 INTEGRATION TESTS PASSED")
