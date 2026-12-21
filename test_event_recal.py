"""Acceptance tests: event-driven recalibration triggers (event_recal.py).

Frank Dec 21, 2026: news watch / dip scanner / sweep escalate to a full
recalibration when needed, even at manual cadence, even with a scheduled
recalibration coming. Pure fakes only — no broker, no Firestore, no model.
Run: .venv/bin/python test_event_recal.py
"""
from datetime import date, timedelta

import event_recal as er
import learning

TODAY = date(2026, 12, 21)  # Monday
CFG = er.EventRecalConfig()


def pf(**over):
    d = {"id": "p1", "name": "Oct 30- AI+Industry", "status": "open",
         "sectors": ["tech_ai"], "capital": 10_000.0,
         "created_at": "2026-10-30T15:00:00+00:00", "cash_remaining": 500.0,
         "pending_order_ids": {}, "rebalance_every_days": 0,  # manual only
         "next_rebalance_date": None,
         "holdings": {"AAA": {"shares": 100, "entry_price": 50.0, "cost": 5000.0},
                      "BBB": {"shares": 40, "entry_price": 100.0, "cost": 4000.0}},
         "rebalance_history": []}
    d.update(over)
    return d


class Fake:
    def __init__(self, preview_orders=None, value=10_000.0):
        self.recal_calls, self.queued = [], {}
        self.preview_orders = preview_orders or [
            {"symbol": "CCC", "side": "BUY", "qty": 10, "price": 50.0}]
        self.value = value

    def recalibrate(self, pid, trigger, reason):
        self.recal_calls.append((pid, trigger, reason))
        return {"orders": [{"symbol": "CCC"}], "errors": []}

    def preview(self, pid):
        return {"preview": True, "orders": self.preview_orders,
                "portfolio_value_before": self.value, "errors": []}

    def queue(self, pid, pending):
        self.queued[pid] = pending


def run(p, signals, fake=None, **kw):
    fake = fake or Fake()
    kw.setdefault("market_open", True)
    return er.evaluate_and_maybe_recalibrate(
        p, signals, CFG, TODAY, recalibrate_fn=fake.recalibrate,
        preview_fn=fake.preview, queue_fn=fake.queue,
        journal_symbol="AAA", **kw), fake


def dip_decision(sym, action="dip_buy", weight=0.04, drop=0.04):
    return {"symbol": sym, "action": action, "proposed_weight": weight,
            "trigger": {"drop_pct": drop}}


# --- signal extraction -----------------------------------------------------
def test_news_signal():
    # sector re-rank deferred by a sale: the old "waits" gap
    s = er.news_signal({"sector_recalibrate": ["tech_ai"], "exit_symbols": ["AAA"]},
                       "recalibrated", CFG)
    assert s and s["kind"] == "news", s
    # sector re-rank that already executed alone: no double recalibration
    assert er.news_signal({"sector_recalibrate": ["tech_ai"], "exit_symbols": []},
                          "recalibrated", CFG) is None
    # held-back re-rank escalates
    assert er.news_signal({"sector_recalibrate": ["energy"], "exit_symbols": []},
                          "flagged", CFG)
    # multiple exits escalate; single exit does not
    assert er.news_signal({"exit_symbols": ["AAA", "BBB"]}, "recalibrated", CFG)
    assert er.news_signal({"exit_symbols": ["AAA"]}, "recalibrated", CFG) is None
    assert er.news_signal({}, "hold", CFG) is None
    print("news signal ok")


def test_dip_signal():
    assert er.dip_signal([dip_decision("NVDA"), dip_decision("TSLA")], CFG)
    assert er.dip_signal([dip_decision("NVDA", weight=0.08)], CFG)          # weight
    assert er.dip_signal([dip_decision("NVDA", drop=0.065)], CFG)           # deep
    assert er.dip_signal([dip_decision("NVDA")], CFG) is None               # lone small dip
    # vetoes/passes never escalate, however many
    assert er.dip_signal([dip_decision("NVDA", "dip_veto", 0.08, 0.09),
                          dip_decision("TSLA", "dip_pass", 0.08, 0.09)], CFG) is None
    print("dip signal ok")


def test_sweep_signal():
    assert er.sweep_signal(2_387.28, 9_740.78, CFG)       # Dec 21 live shape
    assert er.sweep_signal(1_400.0, 10_000.0, CFG) is None  # 14% < 15%
    assert er.sweep_signal(900.0, 5_000.0, CFG) is None     # 18% but < $1,000
    assert er.sweep_signal(5_000.0, 0.0, CFG) is None       # unknown value
    print("sweep signal ok")


# --- firing + guardrails ---------------------------------------------------
def test_fires_at_manual_cadence():
    d, fake = run(pf(), [er.sweep_signal(2_000.0, 10_000.0, CFG)])
    assert d.outcome == "fired", d
    assert fake.recal_calls[0][1] == "event:sweep"
    assert d.journal[0]["action"] == "event_recalibration"
    assert d.journal[0]["symbol"] == "AAA"
    print("fires at manual cadence ok")


def test_same_day_queues_then_consumes_next_day():
    hist = [{"date": TODAY.isoformat(), "trigger": "proactive"}]
    d, fake = run(pf(rebalance_history=hist),
                  [er.news_signal({"sector_recalibrate": ["tech_ai"],
                                   "exit_symbols": ["AAA"]}, "recalibrated", CFG)])
    assert d.outcome == "queued" and not fake.recal_calls, d
    queued = fake.queued["p1"]
    assert queued["kind"] == "news"
    # next trading day: consumed and fired, queue cleared
    fake2 = Fake()
    p2 = pf(rebalance_history=hist, pending_event_recalibration=queued)
    d2 = er.consume_queued(p2, CFG, TODAY + timedelta(days=1), market_open=True,
                           recalibrate_fn=fake2.recalibrate,
                           preview_fn=fake2.preview, queue_fn=fake2.queue,
                           journal_symbol="AAA")
    assert d2.outcome == "fired", d2
    assert fake2.queued["p1"] is None
    print("same-day queue + consume ok")


def test_queue_idempotent_and_expiry():
    sig = er.sweep_signal(2_000.0, 10_000.0, CFG)
    hist = [{"date": TODAY.isoformat(), "trigger": "scheduled"}]
    d, fake = run(pf(rebalance_history=hist), [sig])
    queued = fake.queued["p1"]
    d2, fake2 = run(pf(rebalance_history=hist,
                       pending_event_recalibration=queued), [sig])
    assert d2.outcome == "queued" and "idempotent" in d2.reason
    assert "p1" not in fake2.queued  # not re-stacked / expiry not extended
    fake3 = Fake()
    d3 = er.consume_queued(pf(pending_event_recalibration=queued), CFG,
                           TODAY + timedelta(days=CFG.queue_expiry_days + 1),
                           market_open=True, recalibrate_fn=fake3.recalibrate,
                           preview_fn=fake3.preview, queue_fn=fake3.queue)
    assert d3.outcome == "blocked" and "expired" in d3.reason
    assert fake3.queued["p1"] is None and not fake3.recal_calls
    print("idempotency + expiry ok")


def test_cooldown_and_frequency_cap():
    sig = [er.sweep_signal(2_000.0, 10_000.0, CFG)]
    recent = [{"date": (TODAY - timedelta(days=2)).isoformat(),
               "trigger": "event:dip"}]
    d, fake = run(pf(rebalance_history=recent), sig)
    assert d.outcome == "blocked" and "cooldown" in d.reason
    assert d.journal[0]["action"] == "event_recalibration_pass"
    assert not fake.recal_calls
    capped = [{"date": (TODAY - timedelta(days=n)).isoformat(),
               "trigger": t} for n, t in ((20, "proactive"), (10, "event:news"))]
    d2, fake2 = run(pf(rebalance_history=capped), sig)
    assert d2.outcome == "blocked" and "limit" in d2.reason
    assert not fake2.recal_calls
    print("cooldown + cap ok")


def test_market_closed_queues_pending_approval_blocks():
    sig = [er.dip_signal([dip_decision("NVDA"), dip_decision("TSLA")], CFG)]
    d, fake = run(pf(), sig, market_open=False)
    assert d.outcome == "queued" and not fake.recal_calls
    d2, fake2 = run(pf(), sig, pending_approval=True)
    assert d2.outcome == "blocked" and "approval" in d2.reason
    assert not fake2.recal_calls and "p1" not in fake2.queued
    d3, fake3 = run(pf(), sig, dry_run=True)
    assert d3.outcome == "blocked" and not fake3.recal_calls
    print("closed/approval/dry-run ok")


def test_big_order_waits_for_frank():
    big = Fake(preview_orders=[{"symbol": "NVDA", "side": "BUY",
                                "qty": 20, "price": 100.0}])  # $2,000 = 20%
    d, _ = run(pf(), [er.sweep_signal(3_000.0, 10_000.0, CFG)], fake=big)
    assert d.outcome == "awaiting_approval", d
    assert not big.recal_calls
    assert big.queued["p1"]["awaiting_approval"] is True
    assert d.journal[0]["action"] == "awaiting_approval"
    # consume does not execute it without Frank
    d2 = er.consume_queued(pf(pending_event_recalibration=big.queued["p1"]),
                           CFG, TODAY + timedelta(days=1), market_open=True,
                           recalibrate_fn=big.recalibrate,
                           preview_fn=big.preview, queue_fn=big.queue)
    assert d2.outcome == "awaiting_approval" and not big.recal_calls
    print("approval gate ok")


def test_no_preview_queues_not_blind():
    fake = Fake()
    d = er.evaluate_and_maybe_recalibrate(
        pf(), [er.sweep_signal(2_000.0, 10_000.0, CFG)], CFG, TODAY,
        market_open=True, recalibrate_fn=fake.recalibrate,
        preview_fn=None, queue_fn=fake.queue)
    assert d.outcome == "queued" and not fake.recal_calls
    print("no-preview queue ok")


def test_quiet_day_no_journal_no_trade():
    d, fake = run(pf(), [None, er.dip_signal([dip_decision("NVDA")], CFG)])
    assert d.outcome == "none" and d.journal == [] and not fake.recal_calls
    print("quiet day ok")


def test_combined_signals_one_recalibration():
    sigs = [er.news_signal({"exit_symbols": ["AAA", "BBB"]}, "recalibrated", CFG),
            er.dip_signal([dip_decision("NVDA"), dip_decision("TSLA")], CFG)]
    d, fake = run(pf(), sigs)
    assert d.outcome == "fired" and len(fake.recal_calls) == 1
    assert fake.recal_calls[0][1] == "event:dip+news"
    print("combined signals ok")


def test_journal_actions_gradeable():
    for action in ("event_recalibration", "event_recalibration_pass"):
        assert action in learning.ACTION_DIRECTION
    print("gradeable actions ok")


def test_config_validation():
    try:
        er.config_from_dict({"bogus": 1})
        raise AssertionError("unknown key accepted")
    except ValueError:
        pass
    assert er.load_config("mandate.yaml").enabled is True
    print("config ok")


if __name__ == "__main__":
    test_news_signal()
    test_dip_signal()
    test_sweep_signal()
    test_fires_at_manual_cadence()
    test_same_day_queues_then_consumes_next_day()
    test_queue_idempotent_and_expiry()
    test_cooldown_and_frequency_cap()
    test_market_closed_queues_pending_approval_blocks()
    test_big_order_waits_for_frank()
    test_no_preview_queues_not_blind()
    test_quiet_day_no_journal_no_trade()
    test_combined_signals_one_recalibration()
    test_journal_actions_gradeable()
    test_config_validation()
    print("ALL EVENT RECAL TESTS PASS")
