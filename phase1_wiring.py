"""
phase1_wiring.py — Phase 1 integration glue (learning loop, sources, dip
scanner, cash sweep) used by web_ui.py's scheduled endpoints.

Cadence / cost design (CA$25/mo cap): NO new scheduler. Grading +
post-mortem piggyback the 15:45 recalibrate_due run; the dip scanner
piggybacks the 12:30 proactive news check (and is cheap when SPY is not
down: one batched snapshot, no model call unless a candidate triggers).
EDGAR/GDELT enrichment runs only for held/triggered symbols, rate-limited
in sources.py. Every hook here is failure-isolated: a learning-loop error
must never block or corrupt a trade decision, so callers wrap in try/except
and these functions return status dicts instead of raising where practical.
Paper trading only; execution is injected by web_ui (broker + ledger).
"""

from __future__ import annotations

import math
import os
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence

import cash_sweep
import dip_scanner
import learning
import sources
from evidence import journal_entry

SWEEP_VEHICLES = ("SGOV", "BIL")


# ---------------------------------------------------------------------------
# Journal recording
# ---------------------------------------------------------------------------
def record_decisions(store: Any, entries: Sequence[Dict[str, Any]], portfolio_id: str,
                     prices: Optional[Dict[str, float]] = None,
                     portfolio_name: Optional[str] = None) -> int:
    """Enrich + persist journal entries (idempotent by stable id).

    ``portfolio_name`` is stamped alongside ``portfolio_id`` so a symbol
    held in two portfolios (AMAT, Dec 22 2026) shows as two labelled
    decisions on /learning, not an apparent duplicate."""
    prices = prices or {}
    enriched = []
    for e in entries or []:
        sym = e.get("symbol")
        enriched.append(learning.enrich_entry(
            e, entry_price=prices.get(sym) if sym else None,
            benchmark_prices={"SPY": prices.get("SPY")} if prices.get("SPY") else None,
            portfolio_id=portfolio_id, portfolio_name=portfolio_name))
    return store.record_journal_entries(enriched)


def journal_for_plan(plan: Sequence[Dict[str, Any]], weights: Dict[str, float],
                     notes: Dict[str, Any], review: Dict[str, Any],
                     portfolio_value: float, trigger: str) -> List[Dict[str, Any]]:
    """Journal entries for a recalibration order plan (buys/sells/vetoes),
    so routine trades are graded too, not only news-watch exits."""
    out = []
    vetoed = (review or {}).get("vetoed") or {}
    for o in plan or []:
        sym = o["symbol"]
        action = "veto" if (o["side"] == "BUY" and sym in vetoed) else o["side"].lower()
        note = (notes or {}).get(sym) or {}
        try:
            out.append(journal_entry(
                action=action, symbol=sym,
                thesis=str(note.get("thesis") or note.get("reason") or
                           f"recalibration ({trigger}) target weight {weights.get(sym, 0):.1%}"),
                citations=note.get("citations") or [],
                scores={"target_weight": weights.get(sym), "price": o.get("price")},
                predicted_outcome=("outperform SPY over horizon" if action == "buy"
                                   else "avoid underperformance vs SPY"),
                horizon_days=20,
                confidence=note.get("confidence"),
                sizing_rationale=(f"{o['qty']} shares (~${o['qty'] * o['price']:,.0f}, "
                                  f"{(o['qty'] * o['price'] / portfolio_value if portfolio_value else 0):.1%} "
                                  f"of portfolio) to reach target weight"),
                rejected_alternatives=["hold current position"],
                source="rules", model=(review or {}).get("model", ""),
                tier=(review or {}).get("tier", "medium")))
        except ValueError as e:
            print(f"[phase1] journal entry refused for {sym}: {e}")
    return out


# ---------------------------------------------------------------------------
# Grading + post-mortem (piggybacks recalibrate_due)
# ---------------------------------------------------------------------------
def _histories(closes: Dict[str, Dict[Any, float]]) -> Dict[str, List]:
    return {sym: sorted((d.isoformat() if hasattr(d, "isoformat") else str(d), float(c))
                         for d, c in (series or {}).items())
            for sym, series in (closes or {}).items()}


def equal_weight_history(histories: Dict[str, List], symbols: Sequence[str]) -> List:
    """Equal-weight index (start 100) over symbols with data on each date."""
    by_date: Dict[str, List[float]] = {}
    base: Dict[str, float] = {}
    for sym in symbols:
        series = histories.get(sym) or []
        if not series:
            continue
        base[sym] = series[0][1]
        for d, c in series:
            if base[sym]:
                by_date.setdefault(d, []).append(c / base[sym])
    return sorted((d, 100.0 * sum(v) / len(v)) for d, v in by_date.items() if v)


def grade_and_store(store: Any, closes_fn: Callable, today: Optional[date] = None,
                    llm_call: Optional[Callable[[str], str]] = None) -> Dict[str, Any]:
    """Grade every journal entry whose horizons have matured; on Fridays
    also generate + store the weekly post-mortem (high tier via llm_call)."""
    today = today or datetime.now(timezone.utc).date()
    entries = store.list_journal_entries()
    if not entries:
        return {"graded": 0, "entries": 0, "post_mortem": None}
    symbols = sorted({e["symbol"] for e in entries if e.get("symbol")} | {"SPY"})
    starts = [learning._entry_date(e) for e in entries]
    starts = [s for s in starts if s]
    start = (min(starts) - timedelta(days=7)) if starts else today - timedelta(days=120)
    histories = _histories(closes_fn(symbols, start))
    ew = equal_weight_history(histories, [s for s in symbols if s != "SPY"])
    updated, summary = learning.grade_journal(
        entries, histories, {"SPY": histories.get("SPY", [])}, ew, today=today)
    written = store.update_journal_grades(updated)
    post = None
    if today.weekday() == 4:  # Friday: weekly post-mortem
        week_start = today - timedelta(days=today.weekday())
        report = learning.weekly_post_mortem(updated, week_start, llm_call=llm_call)
        store.save_post_mortem(week_start.isoformat(), report)
        post = week_start.isoformat()
    return {"graded": written, "entries": len(entries), "summary": summary,
            "post_mortem": post,
            "calibration": learning.calibration(updated)}


def memory_lines(store: Any, symbol: Optional[str] = None, action: Optional[str] = None,
                 k: int = 5) -> List[str]:
    """Tier A retrieval for prompt injection; [] when nothing graded yet."""
    try:
        return learning.retrieve_memories(store.list_journal_entries(),
                                          symbol=symbol, action=action, k=k)
    except Exception as e:
        print(f"[phase1] memory retrieval unavailable: {e}")
        return []


# ---------------------------------------------------------------------------
# Evidence enrichment (EDGAR + GDELT corroboration sources)
# ---------------------------------------------------------------------------
def enrich_headlines(alpaca_by_symbol: Dict[str, List[Dict[str, Any]]],
                     days: int = 7) -> Dict[str, List[Dict[str, Any]]]:
    """Merge EDGAR filings + GDELT into Alpaca articles per symbol so
    corroboration() can see independent sources. Failure-isolated per
    symbol (sources.recent_evidence never raises)."""
    if os.environ.get("MERIDIAN_EVIDENCE_ENRICH", "1") == "0":
        return {s: list(a or []) for s, a in (alpaca_by_symbol or {}).items()}
    out = {}
    gdelt_budget = 5  # GDELT politeness spacing makes >5 symbols too slow
    for sym, articles in (alpaca_by_symbol or {}).items():
        try:
            # EDGAR is fast (0.11s spacing) so it runs for every held name;
            # GDELT asks ~5s spacing, so it only runs where Alpaca already
            # found news — corroboration matters exactly there, and a quiet
            # name needs no second source. Keeps the 12:30 run inside cost/
            # latency budget without a new scheduler.
            legs = [list(articles or []),
                    sources.edgar_articles(sym, days=days, timeout=6)]
            if articles and gdelt_budget > 0:
                gdelt_budget -= 1
                legs.append(sources.gdelt_articles(sym, days=days, timeout=6))
            out[sym] = sources.merge_evidence(*legs)
        except Exception as e:  # belt-and-braces; sources already isolates
            print(f"[phase1] evidence enrichment failed for {sym}: {e}")
            out[sym] = list(articles or [])
    return out


# ---------------------------------------------------------------------------
# Dip scanner (piggybacks proactive_check 12:30)
# ---------------------------------------------------------------------------
def dip_candidates(symbols: Sequence[str], quotes: Dict[str, Dict[str, Any]],
                   closes: Dict[str, Dict[Any, float]], quality: Dict[str, float],
                   articles: Dict[str, List[Dict[str, Any]]],
                   holdings: Dict[str, Any], portfolio_value: float) -> List[Dict[str, Any]]:
    """Build scanner candidates from quotes + daily closes (vol/momentum)."""
    out = []
    for sym in symbols:
        q = quotes.get(sym) or {}
        price, prev = q.get("price"), q.get("prev_close")
        if not price or not prev:
            continue
        series = sorted((closes.get(sym) or {}).items())
        closes_list = [float(c) for _, c in series]
        daily_vol = None
        momentum = None
        if len(closes_list) >= 20:
            rets = [math.log(closes_list[i] / closes_list[i - 1])
                    for i in range(len(closes_list) - 19, len(closes_list))
                    if closes_list[i - 1] > 0]
            if len(rets) >= 10:
                mean = sum(rets) / len(rets)
                daily_vol = math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets)) or None
        if len(closes_list) >= 253 and closes_list[-253] > 0:
            momentum = closes_list[-22] / closes_list[-253] - 1.0  # 12-1
        held = holdings.get(sym) or {}
        weight = (held.get("shares", 0) * price / portfolio_value) if portfolio_value else 0.0
        out.append({"symbol": sym, "price": float(price), "prev_close": float(prev),
                    "day_change": float(price) / float(prev) - 1.0,
                    "daily_vol": daily_vol, "quality_pct": quality.get(sym),
                    "momentum_12_1": momentum, "articles": articles.get(sym) or [],
                    "thesis_breaking": None, "current_weight": weight})
    return out


def run_dip_scan(store: Any, portfolio: Dict[str, Any], *, quotes_fn: Callable,
                 closes_fn: Callable, headlines_fn: Callable,
                 quality: Dict[str, float], watchlist: Sequence[str],
                 portfolio_value: float, execute_fn: Optional[Callable] = None,
                 today: Optional[date] = None) -> Dict[str, Any]:
    """One dip-scan pass for a portfolio. Executes dip_buy decisions via
    execute_fn(portfolio, decision) -> order dict when provided and within
    limits; awaiting_approval decisions are recorded for Frank, never
    executed. All decisions journaled. Returns status summary."""
    today = today or datetime.now(timezone.utc).date()
    symbols = sorted(set(watchlist) | {"SPY"})
    quotes = quotes_fn(symbols)
    spy = quotes.get("SPY") or {}
    spy_change = (spy["price"] / spy["prev_close"] - 1.0
                  if spy.get("price") and spy.get("prev_close") else None)
    if spy_change is None or spy_change > dip_scanner.DipConfig().market_down_threshold:
        return {"scanned": 0, "spy_day_change": spy_change, "decisions": [],
                "note": "market not broadly down; scanner idle"}
    closes = closes_fn([s for s in symbols if s != "SPY"], today - timedelta(days=400))
    # Two passes: headlines (Alpaca + EDGAR/GDELT enrichment) are fetched
    # ONLY for names that actually triggered on price/quality — fetching
    # news for the whole watchlist every run would blow the cost/latency
    # budget and corroboration only matters for triggered candidates.
    candidates = dip_candidates([s for s in symbols if s != "SPY"], quotes, closes,
                                quality, {}, portfolio.get("holdings") or {},
                                portfolio_value)
    cfg = dip_scanner.DipConfig()
    triggered = [c["symbol"] for c in candidates
                 if c["day_change"] <= -cfg.drop_trigger_pct
                 and (c.get("quality_pct") or 0) >= cfg.min_quality_pct]
    if triggered:
        articles = enrich_headlines(headlines_fn(triggered, 3))
        for c in candidates:
            c["articles"] = articles.get(c["symbol"]) or []
    journal = store.list_journal_entries()
    recently = {e["symbol"]: e.get("at", "")[:10] for e in journal
                if e.get("action") == "dip_buy" and e.get("symbol")}
    try:
        import llm as _llm
        model, tier = _llm.resolved_model_for_task("thesis_break_judge"), "high"
    except Exception:
        model, tier = "", "high"
    decisions = dip_scanner.scan(candidates, {"spy_day_change": spy_change},
                                 recently_bought=recently, model=model, tier=tier,
                                 today=today)
    executed = []
    for d in decisions:
        if d["action"] == "dip_buy" and execute_fn is not None:
            try:
                order = execute_fn(portfolio, d)
                if order:
                    executed.append(order)
                    d["executed"] = order
            except Exception as e:
                print(f"[phase1] dip execution failed for {d['symbol']}: {e}")
                d["execution_error"] = str(e)
    prices = {s: (quotes.get(s) or {}).get("price") for s in symbols}
    record_decisions(store, [d["journal"] for d in decisions if d.get("journal")],
                     portfolio.get("id", ""), prices,
                     portfolio_name=portfolio.get("name"))
    return {"scanned": len(candidates), "spy_day_change": spy_change,
            "decisions": [{"symbol": d["symbol"], "action": d["action"],
                           "reason": d.get("reason", ""),
                           "proposed_weight": d.get("proposed_weight"),
                           "trigger": d.get("trigger") or {}} for d in decisions],
            "executed": executed}


# ---------------------------------------------------------------------------
# Cash sweep (piggybacks recalibrate_due after recalibration)
# ---------------------------------------------------------------------------
def sweep_plan(portfolio: Dict[str, Any], portfolio_value: float,
               vehicle_price: Optional[float]) -> Dict[str, Any]:
    holdings = portfolio.get("holdings") or {}
    shares = int((holdings.get(cash_sweep.SweepConfig().vehicle) or {}).get("shares", 0))
    return cash_sweep.plan_sweep(float(portfolio.get("cash_remaining", 0.0) or 0.0),
                                 portfolio_value, vehicle_price, shares)


def sweep_status(portfolio: Dict[str, Any], portfolio_value: float,
                 vehicle_price: Optional[float]) -> Dict[str, Any]:
    holdings = portfolio.get("holdings") or {}
    cfg = cash_sweep.SweepConfig()
    shares = int((holdings.get(cfg.vehicle) or {}).get("shares", 0))
    return cash_sweep.sweep_status(float(portfolio.get("cash_remaining", 0.0) or 0.0),
                                   portfolio_value, vehicle_price, shares)


def learning_summary(store: Any,
                     portfolio_names: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Dashboard summary. ``portfolio_names`` ({portfolio_id: name}) labels
    entries recorded before portfolio_name was stamped on the entry itself
    (e.g. the Dec 22, 2026 AMAT pair), so they are distinguishable too."""
    entries = store.list_journal_entries()
    names = portfolio_names or {}
    recent = []
    for e in entries[-20:]:
        row = dict(e)
        row["portfolio_label"] = (row.get("portfolio_name")
                                  or names.get(row.get("portfolio_id"))
                                  or row.get("portfolio_id") or "")
        recent.append(row)
    return {"entries": len(entries),
            "calibration": learning.calibration(entries),
            "post_mortem": store.latest_post_mortem(),
            "recent": recent}
