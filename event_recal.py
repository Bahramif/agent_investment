"""
event_recal.py — event-driven recalibration triggers (paper trading only).

Frank's instruction (Dec 21, 2026): "The news watch dip scanner and sweep
should trigger calibration [recalibration] when needed even if there is a
scheduled recalibration."

Before this module, each subsystem acted only inside its own lane:
  * news watch: a sector re-rank fired only when NO stock had to be sold
    that day ("the sale comes first; a re-rank waits") — and nothing ever
    revisited the waiting re-rank. A manual-cadence portfolio (cadence 0,
    e.g. "Oct 30- AI+Industry") therefore never fully recalibrated unless
    Frank clicked.
  * dip scanner: capped dip buys only; a broad dislocation that qualified
    several names never re-sized the rest of the book.
  * cash sweep: large idle cash was parked in SGOV; nothing asked whether
    it should be put to work per the rulebook instead.

This module is the pure decision layer that escalates those signals to a
FULL recalibration (web_ui.recalibrate_portfolio, same rulebook, risk
checks and pre-trade review as scheduled/manual). It places no orders:
callers inject recalibrate/queue/journal functions.

Guardrails (all journaled when they block a fired trigger):
  * market-hours only — a closed market queues, never trades;
  * one recalibration per day per portfolio (order IDs are date-stamped,
    see proactive_recal.trade_block) — a trigger that fires the same day
    as a targeted exit / scheduled recalibration is QUEUED for the next
    run, not dropped and not forced;
  * cooldown: at least `cooldown_days` between event recalibrations;
  * frequency cap: at most `max_event_per_30d` event+proactive early
    recalibrations in 30 days (the existing early-trade limit);
  * a pending Frank approval (thesis-breaking / >10% exit) blocks event
    recalibration until he decides — never trade around his queue;
  * approval gate on the recalibration plan itself: if the previewed plan
    contains a single order over `approval_weight` of portfolio value, the
    recalibration is queued as awaiting_approval instead of executed;
  * idempotency: a queued trigger carries a stable key; re-firing the same
    signal while one is queued does not stack duplicates, and queued
    triggers expire after `queue_expiry_days`.
  * scheduled cadence remains the backstop and satisfies (clears) a queued
    event trigger; event triggers work at cadence 0 / manual — that is
    the point.

Journaling: every trigger CANDIDATE (signal at/above threshold) produces
one gradeable journal entry — fired, queued, blocked or awaiting approval
— so grading can score the escalation policy itself. Sub-threshold quiet
days journal nothing (same anti-spam rule as the dip scanner).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence

import evidence

EVENT_TRIGGER = "event"          # rebalance_history trigger prefix: event:<kind>


@dataclass(frozen=True)
class EventRecalConfig:
    enabled: bool = True
    # news watch escalation
    news_min_exits: int = 2            # >= this many simultaneous exits = re-rank the book
    # dip scanner escalation (any one suffices)
    dip_min_qualified: int = 2         # >= this many dip_buy/awaiting_approval decisions
    dip_min_total_weight: float = 0.08  # ...or qualified proposed weight >= this share
    dip_single_drop_pct: float = 0.06  # ...or one qualified name down at least this much
    # sweep / idle-cash escalation (both must hold)
    sweep_idle_pct: float = 0.15       # idle cash >= this share of portfolio value
    sweep_min_amount: float = 1000.0   # ...and at least this many dollars
    # guardrails
    cooldown_days: int = 5             # min days between event recalibrations
    max_event_per_30d: int = 2         # event+proactive early recalibrations per 30d
    queue_expiry_days: int = 5         # queued trigger older than this is dropped
    approval_weight: float = evidence.APPROVAL_WEIGHT  # single order > this needs Frank
    horizon_days: int = 20

    def __post_init__(self) -> None:
        if self.news_min_exits < 1 or self.dip_min_qualified < 1:
            raise ValueError("trigger counts must be >= 1")
        for k in ("dip_min_total_weight", "dip_single_drop_pct", "sweep_idle_pct",
                  "approval_weight"):
            if not 0.0 < getattr(self, k) <= 1.0:
                raise ValueError(f"{k} must be in (0, 1]")
        if self.sweep_min_amount < 0 or self.cooldown_days < 0 \
                or self.max_event_per_30d < 0 or self.queue_expiry_days < 1:
            raise ValueError("amounts/counts must be non-negative, expiry >= 1")


def config_from_dict(raw: Optional[Dict[str, Any]]) -> EventRecalConfig:
    raw = dict(raw or {})
    unknown = set(raw) - set(EventRecalConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"event_recalibration: unknown key(s) {sorted(unknown)}")
    return EventRecalConfig(**raw)


def load_config(path: str = "mandate.yaml") -> EventRecalConfig:
    import yaml
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    return config_from_dict(data.get("event_recalibration"))


# ---------------------------------------------------------------------------
# Signal extraction (pure; inputs are the dicts the subsystems already emit)
# ---------------------------------------------------------------------------
def news_signal(review: Optional[Dict[str, Any]], action: str,
                cfg: EventRecalConfig) -> Optional[Dict[str, Any]]:
    """Escalation candidate from one news-watch check, or None.

    Fires when (a) a sector re-rank was judged necessary but a sale came
    first / it was held back, or (b) several holdings must exit at once —
    either way the book's rankings are stale, not just one slot. A sector
    re-rank that already executed (action == 'recalibrated' with no exits)
    is not a candidate: it already did this job."""
    review = review or {}
    sectors = list(review.get("sector_recalibrate") or [])
    exits = list(review.get("exit_symbols") or [])
    if sectors and exits:
        return {"kind": "news", "sectors": sectors, "exits": exits,
                "reason": (f"sector re-rank judged necessary for {', '.join(sectors)} "
                           f"but sale(s) of {', '.join(exits)} came first; "
                           f"full recalibration still owed")}
    if sectors and action == "flagged":
        return {"kind": "news", "sectors": sectors, "exits": exits,
                "reason": (f"sector re-rank for {', '.join(sectors)} was flagged/held back; "
                           f"full recalibration still owed")}
    if len(exits) >= cfg.news_min_exits:
        return {"kind": "news", "sectors": sectors, "exits": exits,
                "reason": (f"{len(exits)} simultaneous exits ({', '.join(exits)}): "
                           f"rankings are stale beyond the exited slots")}
    return None


def dip_signal(decisions: Sequence[Dict[str, Any]],
               cfg: EventRecalConfig) -> Optional[Dict[str, Any]]:
    """Escalation candidate from dip-scanner decisions, or None. Only
    QUALIFIED decisions count (dip_buy / awaiting_approval); passes and
    thesis-breaking vetoes never escalate — a vetoed name must not drag
    the whole book into a re-rank that might buy it back."""
    qualified = [d for d in decisions or []
                 if d.get("action") in ("dip_buy", "awaiting_approval")]
    if not qualified:
        return None
    total_weight = round(sum(float(d.get("proposed_weight") or 0.0) for d in qualified), 6)
    deepest = max((float((d.get("trigger") or {}).get("drop_pct") or 0.0)
                   for d in qualified), default=0.0)
    symbols = sorted(d.get("symbol", "") for d in qualified)
    if len(qualified) >= cfg.dip_min_qualified:
        why = f"{len(qualified)} qualified dip names ({', '.join(symbols)})"
    elif total_weight >= cfg.dip_min_total_weight:
        why = f"qualified dip weight {total_weight:.1%} ({', '.join(symbols)})"
    elif deepest >= cfg.dip_single_drop_pct:
        why = f"qualified name down {deepest:.1%} ({', '.join(symbols)})"
    else:
        return None
    return {"kind": "dip", "symbols": symbols, "qualified": len(qualified),
            "total_weight": total_weight, "deepest_drop": round(deepest, 6),
            "reason": (f"broad dislocation: {why}; re-size the whole book per "
                       f"rulebook instead of only capped dip buys")}


def sweep_signal(idle_cash: float, portfolio_value: float,
                 cfg: EventRecalConfig) -> Optional[Dict[str, Any]]:
    """Escalation candidate from idle cash, or None. Large idle cash is a
    sizing decision the rulebook should make, not just SGOV parking."""
    idle = max(0.0, float(idle_cash or 0.0))
    value = max(0.0, float(portfolio_value or 0.0))
    if value <= 0:
        return None
    pct = idle / value
    if pct >= cfg.sweep_idle_pct and idle >= cfg.sweep_min_amount:
        return {"kind": "sweep", "idle_cash": round(idle, 2),
                "idle_pct": round(pct, 6), "portfolio_value": round(value, 2),
                "reason": (f"idle cash ${idle:,.2f} is {pct:.1%} of the portfolio; "
                           f"recalibrate to put it to work per rulebook instead "
                           f"of only parking it in the T-bill sweep")}
    return None


# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------
def _d(iso: Any) -> Optional[date]:
    if not iso:
        return None
    try:
        return date.fromisoformat(str(iso)[:10])
    except ValueError:
        return None


def _history(p: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(p.get("rebalance_history") or [])


def last_recal_date(p: Dict[str, Any]) -> Optional[date]:
    dates = [d for e in _history(p) if (d := _d(e.get("date")))]
    return max(dates) if dates else _d(p.get("created_at"))


def _early_dates(p: Dict[str, Any], today: date, window_days: int = 30) -> List[date]:
    """Dates of early (proactive/event) recalibrations inside the window —
    the shared early-trade budget."""
    return sorted(d for e in _history(p)
                  if str(e.get("trigger") or "").split(":")[0] in ("proactive", EVENT_TRIGGER)
                  and (d := _d(e.get("date"))) and (today - d).days < window_days)


def _last_event_date(p: Dict[str, Any]) -> Optional[date]:
    dates = [d for e in _history(p)
             if str(e.get("trigger") or "").split(":")[0] == EVENT_TRIGGER
             and (d := _d(e.get("date")))]
    return max(dates) if dates else None


def trigger_key(portfolio_id: str, signal: Dict[str, Any], today: date) -> str:
    raw = f"{portfolio_id}|{signal.get('kind')}|{signal.get('reason', '')}|{today.isoformat()}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


@dataclass
class EventDecision:
    portfolio_id: str
    outcome: str            # fired | queued | blocked | awaiting_approval | none
    reason: str
    signal: Optional[Dict[str, Any]] = None
    journal: List[Dict[str, Any]] = field(default_factory=list)
    recalibration: Dict[str, Any] = field(default_factory=dict)
    queued: Optional[Dict[str, Any]] = None


def _journal(decision_outcome: str, signal: Dict[str, Any], reason: str,
             symbol: Optional[str], cfg: EventRecalConfig,
             at: Optional[datetime]) -> Dict[str, Any]:
    action = {"fired": "event_recalibration",
              "queued": "event_recalibration",
              "awaiting_approval": "awaiting_approval",
              "blocked": "event_recalibration_pass"}[decision_outcome]
    return evidence.journal_entry(
        action=action, symbol=symbol,
        thesis=f"[paper] event recalibration ({signal.get('kind')}): {reason}",
        scores={k: v for k, v in signal.items() if k != "reason"},
        predicted_outcome=("recalibrating now beats waiting for the scheduled/manual "
                           "review over the horizon"
                           if decision_outcome in ("fired", "queued", "awaiting_approval")
                           else "not recalibrating on this event beats recalibrating now "
                                "over the horizon"),
        horizon_days=cfg.horizon_days, confidence=0.6,
        sizing_rationale="full rulebook recalibration; per-order caps and the "
                         ">10% approval gate still apply",
        rejected_alternatives=(["wait for scheduled/manual recalibration"]
                               if decision_outcome != "blocked"
                               else ["recalibrate immediately despite the guardrail"]),
        source="rules", model="", tier="rules", at=at)


def evaluate_and_maybe_recalibrate(
        p: Dict[str, Any], signals: Sequence[Optional[Dict[str, Any]]],
        cfg: EventRecalConfig, today: date, *,
        market_open: bool, dry_run: bool = False,
        pending_approval: bool = False,
        recalibrate_fn: Callable[[str, str, str], Dict[str, Any]],
        preview_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
        queue_fn: Optional[Callable[[str, Optional[Dict[str, Any]]], None]] = None,
        journal_symbol: Optional[str] = None,
        at: Optional[datetime] = None) -> EventDecision:
    """One escalation pass for one portfolio.

    recalibrate_fn(portfolio_id, trigger, reason) -> result dict (error key
    on failure). preview_fn(portfolio_id) -> {orders, portfolio_value_before}
    for the >10% approval gate; without it the gate cannot be checked and
    the recalibration does not execute autonomously (queued instead).
    queue_fn(portfolio_id, pending_or_None) persists/clears the queue.
    Cadence is deliberately NOT consulted: manual/0 cadence portfolios are
    exactly who this is for."""
    pid = p.get("id", "")
    candidates = [s for s in signals or [] if s]
    if not cfg.enabled or not candidates:
        return EventDecision(pid, "none", "no event trigger at/above threshold")
    signal = candidates[0]
    kinds = sorted({s["kind"] for s in candidates})
    if len(candidates) > 1:
        signal = {**signal, "kind": "+".join(kinds),
                  "reason": "; ".join(s["reason"] for s in candidates)}
    reason = signal["reason"]
    key = trigger_key(pid, signal, today)

    def done(outcome: str, why: str, **kw) -> EventDecision:
        full = f"{reason} — {why}" if why else reason
        return EventDecision(pid, outcome, full, signal,
                             journal=[_journal(outcome, signal, full,
                                               journal_symbol, cfg, at)], **kw)

    def queue(why: str) -> EventDecision:
        pending = {"key": key, "kind": signal["kind"], "reason": reason,
                   "signal": signal, "queued_at": today.isoformat(),
                   "expires_at": (today + timedelta(days=cfg.queue_expiry_days)).isoformat()}
        existing = p.get("pending_event_recalibration") or {}
        if existing.get("key") == key or (
                existing.get("kind") == signal["kind"]
                and existing.get("reason") == reason):
            return done("queued", f"{why}; identical trigger already queued "
                                  f"(idempotent, not stacked)", queued=existing)
        if queue_fn is not None and not dry_run:
            queue_fn(pid, pending)
        return done("queued", why, queued=pending)

    if dry_run:
        return done("blocked", "dry run: assessed and journaled only, never trades")
    if p.get("status") != "open":
        return done("blocked", "portfolio not open")
    if pending_approval:
        return done("blocked", "awaiting Frank's approval on a pending exit; "
                               "event recalibration must not trade around his queue")
    last_event = _last_event_date(p)
    if last_event and (today - last_event).days < cfg.cooldown_days:
        return done("blocked", f"cooldown: last event recalibration "
                               f"{last_event.isoformat()}, min interval "
                               f"{cfg.cooldown_days} days")
    early = _early_dates(p, today)
    if len(early) >= cfg.max_event_per_30d:
        return done("blocked", f"early-recalibration limit reached "
                               f"({len(early)} in 30 days, max {cfg.max_event_per_30d})")
    if not market_open:
        return queue("market closed; queued for the next market-hours run")
    if last_recal_date(p) == today:
        return queue("already recalibrated today (date-stamped order IDs); "
                     "queued for the next trading day")
    if p.get("pending_order_ids"):
        return queue("orders from the last rebalance still filling; queued")

    # Approval gate on the plan itself: preview first, never execute a
    # single order over approval_weight without Frank.
    if preview_fn is None:
        return queue("no plan preview available to check the >10% approval "
                     "gate; queued rather than executed blind")
    try:
        preview = preview_fn(pid) or {}
    except Exception as e:
        return done("blocked", f"plan preview failed ({type(e).__name__}: {e}); not traded")
    if preview.get("error"):
        return done("blocked", f"plan preview refused: {preview['error']}")
    value = float(preview.get("portfolio_value_before") or 0.0)
    big = [o for o in preview.get("orders") or []
           if value > 0 and float(o.get("qty") or 0) * float(o.get("price") or 0)
           > cfg.approval_weight * value]
    if big:
        names = ", ".join(f"{o.get('symbol')} {o.get('side')}" for o in big)
        pending = {"key": key, "kind": signal["kind"], "reason": reason,
                   "signal": signal, "queued_at": today.isoformat(),
                   "expires_at": (today + timedelta(days=cfg.queue_expiry_days)).isoformat(),
                   "awaiting_approval": True, "big_orders": names}
        if queue_fn is not None:
            queue_fn(pid, pending)
        return done("awaiting_approval",
                    f"plan contains order(s) over {cfg.approval_weight:.0%} of "
                    f"portfolio value ({names}); awaiting Frank's approval",
                    queued=pending)

    result = recalibrate_fn(pid, f"{EVENT_TRIGGER}:{signal['kind']}", reason) or {}
    if result.get("error"):
        return done("blocked", f"recalibration failed: {result['error']}",
                    recalibration=result)
    if queue_fn is not None and p.get("pending_event_recalibration"):
        queue_fn(pid, None)          # satisfied; clear any queued trigger
    return done("fired", "full recalibration executed", recalibration=result)


def consume_queued(p: Dict[str, Any], cfg: EventRecalConfig, today: date, *,
                   market_open: bool, pending_approval: bool = False,
                   recalibrate_fn: Callable[[str, str, str], Dict[str, Any]],
                   preview_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
                   queue_fn: Optional[Callable[[str, Optional[Dict[str, Any]]], None]] = None,
                   journal_symbol: Optional[str] = None,
                   at: Optional[datetime] = None) -> EventDecision:
    """Execute a previously queued event trigger when conditions allow.
    Expired or approval-waiting queues are reported, not silently dropped;
    awaiting_approval queues need Frank (approve route clears/executes)."""
    pid = p.get("id", "")
    pending = p.get("pending_event_recalibration") or None
    if not pending:
        return EventDecision(pid, "none", "no queued event recalibration")
    signal = pending.get("signal") or {"kind": pending.get("kind", "event"),
                                       "reason": pending.get("reason", "")}
    expires = _d(pending.get("expires_at"))
    if expires and today > expires:
        if queue_fn is not None:
            queue_fn(pid, None)
        return EventDecision(pid, "blocked",
                             f"queued event trigger expired {expires.isoformat()}; dropped",
                             signal,
                             journal=[_journal("blocked", signal,
                                               "queued trigger expired before it could run",
                                               journal_symbol, cfg, at)])
    if pending.get("awaiting_approval"):
        return EventDecision(pid, "awaiting_approval",
                             "queued event recalibration awaiting Frank's approval "
                             f"({pending.get('big_orders', '>10% order')})", signal)
    return evaluate_and_maybe_recalibrate(
        p, [signal], cfg, today, market_open=market_open,
        pending_approval=pending_approval, recalibrate_fn=recalibrate_fn,
        preview_fn=preview_fn, queue_fn=queue_fn,
        journal_symbol=journal_symbol, at=at)
