"""
learning.py — Phase 1 learning loop for Meridian (paper trading).

What this module does
---------------------
Phase 0 (``evidence.journal_entry``) writes an auditable decision record for
every decision: action, symbol, thesis, citations, scores, predicted
outcome, horizon, confidence, sizing rationale, rejected alternatives,
source, price feed, model and tier. This module turns those records into
evidence about whether the decisions were any good, and — within strict
limits — into better future decisions:

  * ``enrich_entry``      stamp a journal entry with a stable id, the entry
                          price, benchmark levels, an inferred direction and
                          an empty ``grades`` dict, ready to be graded later.
  * ``grade_entry`` /     grade a decision at 1/5/20/60 trading days against
    ``grade_journal``     SPY and an equal-weight benchmark. Holds, vetoes
                          and passes are graded too: not trading has a
                          counterfactual (avoided loss / missed gain), and a
                          system that only grades its trades learns to trade.
  * ``calibration``       reliability bins, Brier score, and breakdowns by
                          model / tier / action, so "90% confident" can be
                          checked against how often it was right.
  * ``classify_mistake``  a 9-class, rule-based mistake taxonomy. Rules, not
                          a model, so the classification itself is auditable
                          and cannot hallucinate a cause.
  * ``weekly_post_mortem`` deterministic summary of a week's graded
                          decisions; optionally narrated by an injected LLM
                          call (post_mortem task = high tier, see ``llm.py``)
                          that is given only the computed numbers.
  * ``retrieve_memories`` Tier A learning: the most relevant past *graded*
                          decisions, formatted for prompt injection with
                          outcome and lesson.

Frank's learning ceiling (Dec 20, 2026) and how it is encoded here
-------------------------------------------------------------------
  * Tier A — memory: past graded decisions may be retrieved into prompts
    (``retrieve_memories``). This is the only learning that reaches a live
    decision automatically.
  * Tier B — validated parameters: a parameter change may be *proposed* and
    *shadow-evaluated* against graded history
    (``propose_parameter_change`` / ``shadow_evaluate``). Shadow evaluation
    changes nothing live; it only compares would-be vs actual on decisions
    already taken.
  * Tier C — policy proposals: anything beyond that is a proposal for Frank.
    NO self-approved policy changes: every proposal dict carries
    ``requires_frank_approval=True``, ``frank_approved=False``,
    ``approved=False`` and ``applied=False``, and this module deliberately
    has no ``apply_*`` function. The best status a proposal can reach here
    is ``awaiting_frank_approval``.
  * NO online fine-tuning: nothing here trains, fine-tunes or updates model
    weights, and nothing writes back into a model.
  * Minimum samples before adaptation: proposals below ``min_samples``
    graded decisions (default 30) are blocked as ``insufficient_samples``.
  * Shadow mode before approval: a proposal with enough samples starts in
    ``shadow``; only a shadow evaluation that is simulable, sufficiently
    sampled and not worse than actual can move it to
    ``awaiting_frank_approval`` — still not applied.
  * Rollback: ``rollback_record`` produces the revert instruction for a
    proposal (restore the current value, verify, log). Like everything
    here it is a record for a human to execute, not an execution.

Purity: every function is pure and offline. Clock (``today`` / ``now``),
price histories and the LLM call are injected by the caller. No network, no
credentials, no file or database access. The only import beyond the
standard library is a lazy, best-effort ``import llm`` inside
``weekly_post_mortem`` to name the routed model/tier (env lookup only);
if that fails the tier is still reported as "high" per ``llm.TASK_TIER``.

Grading conventions (chosen once, documented, applied everywhere)
-----------------------------------------------------------------
  * Direction is inferred from the action: buy/dip_buy are ``long``;
    sell/exit/veto/dip_pass/awaiting_approval (a proposed sell awaiting
    Frank, per ``proactive_recal``) are ``avoid``; hold and
    hold_pending_corroboration (a held position not sold on a single
    uncorroborated headline) are ``hold`` — graded like a long, because
    keeping the position is the decision. Unknown actions are ``neutral``
    and always grade ``neutral``.
  * The primary yardstick is excess return vs SPY (symbol return minus
    benchmark return, arithmetic), falling back to equal-weight, then to
    absolute return if no benchmark history is available. A buy that rises
    but lags SPY is graded incorrect: the capital had a better home. A sell
    of a stock that falls less than SPY is likewise incorrect.
  * ``signed_excess = direction_sign * excess`` is positive when the
    decision was right. Outcome is ``correct`` / ``incorrect`` outside a
    neutral band (default 50bp) and ``neutral`` inside it.
  * Brier contribution is ``(confidence - y) ** 2`` with y = 1 correct,
    0 incorrect, 0.5 neutral; ``None`` when confidence is missing or the
    direction is neutral (no event was predicted).
  * Grades are stored under string horizon keys ("1", "5", "20", "60") so
    entries stay JSON/Firestore-serialisable; readers here accept int keys
    too, for entries built in memory.
  * A horizon is graded only when that many trading bars exist after the
    entry bar (and on/before ``today`` when given). Insufficient bars mean
    *no grade*, never an extrapolated one. A history whose nearest bar is
    far from the entry date is treated as the wrong history, not graded.
  * One journal record per portfolio decision, but one *sample* per unique
    prediction in aggregate statistics. The news watch shares one verdict
    per stock per day across portfolios (``proactive_recal.NewsBook``), so a
    symbol held in two portfolios (AMAT, Dec 22 2026) journals two hold
    records with the same confidence/prediction and — grading being a
    function of symbol/action/date — identical grades. Both records stay
    (each is that portfolio's auditable decision, with its own weight), but
    calibration/Brier, post-mortem counts, memory retrieval and the
    min-samples gate collapse exact duplicate predictions (see
    ``_prediction_key``) so one shared judgment is not double-weighted.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HORIZONS: Tuple[int, ...] = (1, 5, 20, 60)
NEUTRAL_BAND = 0.005          # |signed excess| <= 50bp grades "neutral"
MIN_SAMPLES_DEFAULT = 30      # graded decisions before any adaptation talk
_BENCHMARK_ALIASES = {"spy": "SPY", "equal_weight": "equal_weight",
                      "equal-weight": "equal_weight", "ew": "equal_weight",
                      "equalweight": "equal_weight"}

# action -> (direction, sign). Sign +1 profits from outperformance,
# -1 profits from underperformance (avoided loss), 0 makes no claim.
ACTION_DIRECTION: Dict[str, Tuple[str, int]] = {
    "buy": ("long", 1),
    "dip_buy": ("long", 1),
    "sell": ("avoid", -1),
    "exit": ("avoid", -1),
    "veto": ("avoid", -1),
    "dip_pass": ("avoid", -1),
    # proactive_recal: a thesis-breaking sell proposed but not executed
    # pending Frank's approval — grade the recommendation, not the fill.
    "awaiting_approval": ("avoid", -1),
    "hold": ("hold", 1),
    # proactive_recal: held position NOT sold on a single uncorroborated
    # headline — keeping the exposure is the decision being graded.
    "hold_pending_corroboration": ("hold", 1),
    # event_recal: full recalibration fired/queued on a news/dip/sweep
    # event — keeping/re-ranking exposure is the decision graded; the pass
    # is its mirror (guardrail said wait).
    "event_recalibration": ("hold", 1),
    "event_recalibration_pass": ("hold", 1),
}


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------
def _parse_date(value: Any) -> Optional[date]:
    """date / datetime / ISO string -> date, or None if unparseable."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    s = str(value).strip()
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def _entry_date(entry: Dict[str, Any]) -> Optional[date]:
    return _parse_date(entry.get("entry_date") or entry.get("at"))


def _float_or_none(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _confidence(entry: Dict[str, Any]) -> Optional[float]:
    c = _float_or_none(entry.get("confidence"))
    return None if c is None else max(0.0, min(1.0, c))


def _benchmark_key(name: Any) -> str:
    s = str(name).strip()
    return _BENCHMARK_ALIASES.get(s.lower(), s)


def direction_for_action(action: Any) -> Tuple[str, int]:
    """(direction, sign) for a journal action; unknown actions are neutral
    rather than guessed into a claim the decision never made. A few obvious
    compound spellings are recognised before giving up."""
    a = str(action or "").strip().lower()
    if a in ACTION_DIRECTION:
        return ACTION_DIRECTION[a]
    if "dip" in a and "buy" in a:
        return ("long", 1)
    if a.endswith("_buy") or a == "add":
        return ("long", 1)
    if any(tok in a for tok in ("sell", "exit", "veto", "pass", "trim")):
        return ("avoid", -1)
    if "hold" in a:
        return ("hold", 1)
    return ("neutral", 0)


def _normalise_history(history: Any) -> List[Tuple[date, float]]:
    """Price history -> sorted [(date, close)].

    Accepts the documented list of (date_iso, close) pairs, a list of
    {"date": ..., "close": ...} dicts, or a {date_iso: close} mapping.
    Unparseable / non-positive bars are dropped, never repaired; on a
    duplicate date the last bar wins."""
    bars: Dict[date, float] = {}
    if not history:
        return []
    items = history.items() if isinstance(history, dict) else history
    for item in items or []:
        if isinstance(item, dict):
            d = _parse_date(item.get("date") or item.get("at"))
            close = _float_or_none(item.get("close", item.get("price")))
        else:
            try:
                raw_date, raw_close = item[0], item[1]
            except (TypeError, IndexError, KeyError):
                continue
            d, close = _parse_date(raw_date), _float_or_none(raw_close)
        if d is not None and close is not None and close > 0:
            bars[d] = close
    return sorted(bars.items())


def _grade_items(entry: Dict[str, Any]) -> List[Tuple[int, Dict[str, Any]]]:
    """[(horizon, grade)] sorted by horizon, accepting str or int keys."""
    out = []
    for key, grade in (entry.get("grades") or {}).items():
        try:
            horizon = int(key)
        except (TypeError, ValueError):
            continue
        if isinstance(grade, dict):
            out.append((horizon, grade))
    return sorted(out)


def _selected_grade(entry: Dict[str, Any],
                    horizon: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """The one grade that represents an entry in aggregate statistics.

    Explicit ``horizon`` wins. Otherwise the grade closest to the entry's
    stated ``horizon_days`` (the horizon the decision itself claimed), else
    the longest available grade (the most mature evidence)."""
    items = _grade_items(entry)
    if not items:
        return None
    if horizon is not None:
        for h, grade in items:
            if h == int(horizon):
                return grade
        return None
    stated = entry.get("horizon_days")
    if stated is not None:
        try:
            target = int(stated)
            return min(items, key=lambda hg: (abs(hg[0] - target), -hg[0]))[1]
        except (TypeError, ValueError):
            pass
    return items[-1][1]


def _prediction_key(entry: Dict[str, Any]) -> Tuple[Any, ...]:
    """Identity of the *prediction* an entry makes, ignoring which
    portfolio recorded it.

    Two entries with the same key are the same judgment recorded twice —
    e.g. AMAT held in two portfolios on Dec 22, 2026: the news watch shares
    one verdict per stock per day across portfolios, so both hold records
    carry the same confidence, citations and predicted outcome, and grading
    (a function of symbol/action/date) gives them identical grades. Thesis
    text and position weight are deliberately excluded: the thesis string
    joins that portfolio's other holdings' reasons and the weight is
    portfolio-specific, so neither distinguishes the prediction. Entries
    with no symbol never collapse — a portfolio-level event is its own
    decision. A re-judged verdict (new headlines, different confidence or
    citations) has a different key and still counts separately."""
    symbol = entry.get("symbol")
    if not symbol:
        return ("__unique__", entry.get("id") or id(entry))
    day = _entry_date(entry)
    cites = tuple(sorted(
        (str(c.get("headline") or ""), str(c.get("url") or ""))
        if isinstance(c, dict) else (str(c), "")
        for c in (entry.get("citations") or [])))
    return (day.isoformat() if day else str(entry.get("at") or "")[:10],
            str(symbol).upper(), str(entry.get("action") or "").lower(),
            _confidence(entry), entry.get("horizon_days"),
            str(entry.get("predicted_outcome") or ""),
            str(entry.get("source") or ""), str(entry.get("model") or ""),
            str(entry.get("tier") or ""), cites)


def _dedupe_pairs(pairs: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]]
                  ) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """First (entry, grade) per unique prediction, order preserved."""
    seen = set()
    out = []
    for entry, grade in pairs:
        key = _prediction_key(entry)
        if key in seen:
            continue
        seen.add(key)
        out.append((entry, grade))
    return out


def _mean(values: Sequence[float]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _round(value: Optional[float], digits: int = 6) -> Optional[float]:
    return None if value is None else round(float(value), digits)


# ---------------------------------------------------------------------------
# Enrichment: journal entry -> gradeable record
# ---------------------------------------------------------------------------
def _stable_id(entry: Dict[str, Any], portfolio_id: Any) -> str:
    """Hash of the fields that identify the decision itself. Entry price and
    benchmarks are deliberately excluded: correcting a price must not mint a
    new decision. Citations are identified by headline+url."""
    cites = [{"headline": c.get("headline"), "url": c.get("url")}
             if isinstance(c, dict) else {"headline": str(c), "url": None}
             for c in (entry.get("citations") or [])]
    identity = {
        "portfolio_id": portfolio_id,
        "at": entry.get("at"), "action": entry.get("action"),
        "symbol": entry.get("symbol"), "thesis": entry.get("thesis"),
        "predicted_outcome": entry.get("predicted_outcome"),
        "horizon_days": entry.get("horizon_days"),
        "confidence": entry.get("confidence"),
        "source": entry.get("source"), "model": entry.get("model"),
        "tier": entry.get("tier"), "citations": cites,
    }
    blob = json.dumps(identity, sort_keys=True, default=str).encode("utf-8")
    return "dec_" + hashlib.sha256(blob).hexdigest()[:16]


def enrich_entry(entry: Dict[str, Any], *, entry_price: Optional[float] = None,
                 benchmark_prices: Optional[Dict[str, float]] = None,
                 portfolio_id: Optional[str] = None,
                 portfolio_name: Optional[str] = None) -> Dict[str, Any]:
    """Copy of a journal entry, ready for later grading.

    Adds: ``id`` (stable hash; an existing id is kept), ``entry_price``,
    ``benchmarks`` (e.g. {"SPY": ..., "equal_weight": ...}), ``direction``
    and ``direction_sign`` inferred from the action, ``portfolio_id``,
    ``portfolio_name`` (display label so the same symbol held in two
    portfolios is distinguishable on /learning; deliberately NOT part of
    the stable id — renaming a portfolio must not mint a new decision),
    ``entry_date`` and ``grades`` ({} for a fresh entry; existing grades are
    preserved so re-enriching never destroys evidence). The input is not
    mutated. Non-positive prices are a caller bug and raise."""
    out = copy.deepcopy(entry)
    pid = portfolio_id if portfolio_id is not None else out.get("portfolio_id")
    out["portfolio_id"] = pid
    pname = portfolio_name if portfolio_name is not None else out.get("portfolio_name")
    out["portfolio_name"] = str(pname)[:120] if pname else None
    out["id"] = out.get("id") or _stable_id(out, pid)

    price = _float_or_none(entry_price if entry_price is not None
                           else out.get("entry_price"))
    if price is not None and price <= 0:
        raise ValueError(f"entry_price must be positive, got {entry_price!r}")
    out["entry_price"] = price

    benchmarks: Dict[str, float] = {}
    for name, level in (benchmark_prices or out.get("benchmarks") or {}).items():
        level_f = _float_or_none(level)
        if level_f is None:
            continue
        if level_f <= 0:
            raise ValueError(f"benchmark price for {name!r} must be positive")
        benchmarks[_benchmark_key(name)] = level_f
    out["benchmarks"] = benchmarks

    direction, sign = direction_for_action(out.get("action"))
    out["direction"], out["direction_sign"] = direction, sign
    entry_day = _entry_date(out)
    out["entry_date"] = entry_day.isoformat() if entry_day else None
    if not isinstance(out.get("grades"), dict):
        out["grades"] = {}
    return out


# ---------------------------------------------------------------------------
# Grading
# ---------------------------------------------------------------------------
def _horizon_close(bars: List[Tuple[date, float]], entry_day: date,
                   horizon: int) -> Optional[Tuple[date, float, Optional[float]]]:
    """(grade_date, close, base_close) ``horizon`` trading bars after entry.

    The entry bar is the last bar on/before the entry date. If the history
    starts just after entry (decision taken before the first supplied bar),
    the first bar counts as one trading day after entry. A history whose
    nearest bar is >10 calendar days from entry is not this decision's
    history and grades nothing. ``base_close`` is None in the starts-after
    case, where only a supplied entry price can anchor the return."""
    if not bars:
        return None
    base_idx = -1
    for i, (d, _close) in enumerate(bars):
        if d <= entry_day:
            base_idx = i
        else:
            break
    nearest = min(abs((d - entry_day).days) for d, _ in bars)
    if nearest > 10:
        return None
    idx = base_idx + horizon
    if idx < 0 or idx >= len(bars):
        return None  # not enough bars yet — no grade, never extrapolated
    grade_day, close = bars[idx]
    base_close = bars[base_idx][1] if base_idx >= 0 else None
    return grade_day, close, base_close


def grade_entry(entry: Dict[str, Any],
                price_history: Any = None,
                benchmark_histories: Optional[Dict[str, Any]] = None,
                equal_weight_history: Any = None,
                today: Any = None,
                *, horizons: Sequence[int] = HORIZONS,
                neutral_band: float = NEUTRAL_BAND) -> Dict[str, Any]:
    """Copy of ``entry`` with grades added for every horizon that has enough
    bars. Existing grades for other horizons are preserved; a horizon that
    cannot be graded yet is simply absent.

    ``price_history`` / benchmark histories are lists of (date_iso, close).
    ``benchmark_histories`` maps name -> history (e.g. "SPY");
    ``equal_weight_history`` is shorthand for the "equal_weight" benchmark.
    ``today`` (date/datetime/ISO) truncates histories so future bars can
    never grade a decision early; omit it to grade against exactly the
    history supplied. Returns use the enriched entry/benchmark prices as
    denominators when present, else the entry bar's close."""
    out = enrich_entry(entry)  # idempotent: keeps id, prices, existing grades
    entry_day = _entry_date(out)
    if entry_day is None:
        return out
    cutoff = _parse_date(today)

    def truncated(history: Any) -> List[Tuple[date, float]]:
        bars = _normalise_history(history)
        return [b for b in bars if cutoff is None or b[0] <= cutoff]

    symbol_bars = truncated(price_history)
    bench_bars: Dict[str, List[Tuple[date, float]]] = {}
    for name, history in (benchmark_histories or {}).items():
        bench_bars[_benchmark_key(name)] = truncated(history)
    if equal_weight_history is not None:
        bench_bars["equal_weight"] = truncated(equal_weight_history)

    direction, sign = direction_for_action(out.get("action"))
    out["direction"], out["direction_sign"] = direction, sign
    confidence = _confidence(out)
    entry_price = _float_or_none(out.get("entry_price"))
    bench_levels = {_benchmark_key(k): _float_or_none(v)
                    for k, v in (out.get("benchmarks") or {}).items()}

    for horizon in horizons:
        horizon = int(horizon)
        hit = _horizon_close(symbol_bars, entry_day, horizon)
        if hit is None:
            continue
        grade_day, close, base_close = hit
        anchor = entry_price if entry_price else base_close
        if not anchor:
            continue  # no entry price and no entry bar: return is unknowable
        symbol_return = close / anchor - 1.0

        bench_returns: Dict[str, Optional[float]] = {}
        for name, bars in bench_bars.items():
            b_hit = _horizon_close(bars, entry_day, horizon)
            if b_hit is None:
                bench_returns[name] = None
                continue
            _b_day, b_close, b_base = b_hit
            b_anchor = bench_levels.get(name) or b_base
            bench_returns[name] = (b_close / b_anchor - 1.0) if b_anchor else None

        excess_vs = {name: (symbol_return - ret if ret is not None else None)
                     for name, ret in bench_returns.items()}
        primary = next((name for name in ("SPY", "equal_weight")
                        if excess_vs.get(name) is not None), None)
        excess = excess_vs[primary] if primary else symbol_return
        signed = sign * excess

        if sign == 0 or abs(signed) <= neutral_band:
            outcome, correct = "neutral", None
        elif signed > 0:
            outcome, correct = "correct", True
        else:
            outcome, correct = "incorrect", False
        if confidence is None or sign == 0:
            brier = None
        else:
            y = 1.0 if correct is True else 0.0 if correct is False else 0.5
            brier = (confidence - y) ** 2

        grade: Dict[str, Any] = {
            "horizon_days": horizon,
            "entry_date": entry_day.isoformat(),
            "grade_date": grade_day.isoformat(),
            "entry_price": _round(anchor),
            "exit_price": _round(close),
            "symbol_return": _round(symbol_return),
            "spy_return": _round(bench_returns.get("SPY")),
            "equal_weight_return": _round(bench_returns.get("equal_weight")),
            "benchmark_returns": {k: _round(v) for k, v in bench_returns.items()},
            "excess_vs_spy": _round(excess_vs.get("SPY")),
            "excess_vs_equal_weight": _round(excess_vs.get("equal_weight")),
            "excess": _round(excess),
            "primary_benchmark": primary or "absolute",
            "direction": direction,
            "direction_sign": sign,
            "signed_excess": _round(signed),
            "outcome": outcome,
            "correct": correct,
            "confidence": confidence,
            "brier": _round(brier),
            # Counterfactual bookkeeping for non-trades (and exits): what
            # not holding saved, or what it cost. Zero for longs, where the
            # signed excess already is the result.
            "avoided_loss": _round(max(0.0, -excess)) if sign < 0 else 0.0,
            "missed_gain": _round(max(0.0, excess)) if sign < 0 else 0.0,
        }
        grade["mistake_class"] = classify_mistake(out, grade)
        out["grades"][str(horizon)] = grade
    return out


def grade_journal(entries: Sequence[Dict[str, Any]],
                  price_histories: Optional[Dict[str, Any]] = None,
                  benchmark_histories: Optional[Dict[str, Any]] = None,
                  equal_weight_history: Any = None,
                  today: Any = None,
                  *, horizons: Sequence[int] = HORIZONS,
                  neutral_band: float = NEUTRAL_BAND
                  ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Grade every entry against ``price_histories[symbol]``.

    Returns ``(updated_entries, summary)``. Entries whose symbol has no
    history, or not enough bars, come back ungraded — counted in the
    summary, never silently dropped."""
    updated: List[Dict[str, Any]] = []
    for entry in entries or []:
        history = (price_histories or {}).get(entry.get("symbol"))
        updated.append(grade_entry(entry, history, benchmark_histories,
                                   equal_weight_history, today,
                                   horizons=horizons, neutral_band=neutral_band))
    # Every record is graded above; aggregate counts collapse duplicate
    # predictions (same shared verdict recorded by two portfolios) so one
    # judgment is one sample. n_entries/n_graded stay record counts.
    unique = []
    seen_keys = set()
    for e in updated:
        key = _prediction_key(e)
        if key not in seen_keys:
            seen_keys.add(key)
            unique.append(e)
    by_horizon: Dict[str, Dict[str, Any]] = {}
    for horizon in horizons:
        grades = [e["grades"][str(int(horizon))] for e in unique
                  if str(int(horizon)) in (e.get("grades") or {})]
        by_horizon[str(int(horizon))] = {
            "n": len(grades),
            "correct": sum(1 for g in grades if g["outcome"] == "correct"),
            "incorrect": sum(1 for g in grades if g["outcome"] == "incorrect"),
            "neutral": sum(1 for g in grades if g["outcome"] == "neutral"),
            "mean_signed_excess": _round(_mean([g["signed_excess"] for g in grades])),
            "mean_brier": _round(_mean([g["brier"] for g in grades
                                        if g.get("brier") is not None])),
        }
    summary = {
        "n_entries": len(updated),
        "n_graded": sum(1 for e in updated if e.get("grades")),
        "n_ungraded": sum(1 for e in updated if not e.get("grades")),
        "n_unique_predictions": len(unique),
        "n_duplicates_collapsed": len(updated) - len(unique),
        "by_horizon": by_horizon,
        "calibration": calibration(updated),
    }
    return updated, summary


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
_CALIBRATION_BINS = [(0.0, 0.5), (0.5, 0.6), (0.6, 0.7),
                     (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]


def _breakdown(pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]],
               key: str) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    for entry, grade in pairs:
        groups.setdefault(str(entry.get(key) or "(unknown)"), []).append((entry, grade))
    out: Dict[str, Dict[str, Any]] = {}
    for name in sorted(groups):
        rows = groups[name]
        correct = sum(1 for _e, g in rows if g.get("outcome") == "correct")
        incorrect = sum(1 for _e, g in rows if g.get("outcome") == "incorrect")
        out[name] = {
            "n": len(rows), "correct": correct, "incorrect": incorrect,
            "neutral": len(rows) - correct - incorrect,
            "accuracy": _round(correct / (correct + incorrect))
                        if (correct + incorrect) else None,
            "brier": _round(_mean([g["brier"] for _e, g in rows
                                   if g.get("brier") is not None])),
            "mean_confidence": _round(_mean([_confidence(e) for e, _g in rows
                                             if _confidence(e) is not None])),
            "mean_signed_excess": _round(_mean([g.get("signed_excess")
                                                for _e, g in rows])),
        }
    return out


def calibration(entries: Sequence[Dict[str, Any]],
                horizon: Optional[int] = None) -> Dict[str, Any]:
    """Reliability of stated confidence over graded entries.

    One grade per entry: the ``horizon`` grade if given, else the grade
    closest to the entry's stated horizon, else its longest grade (see
    ``_selected_grade``). Bins are [lo, hi) except the last, which includes
    1.0. ``accuracy`` is correct / (correct + incorrect) — neutrals are
    reported, not counted as half-right — while the Brier score includes
    neutrals at y=0.5. Entries without confidence count toward n and
    accuracy but not toward bins/Brier. Duplicate predictions — the same
    shared verdict journaled by two portfolios holding the symbol — count
    once (``_prediction_key``); ``n_duplicates_collapsed`` says how many
    records that removed, and ``n_entries`` stays the record count."""
    pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for entry in entries or []:
        grade = _selected_grade(entry, horizon)
        if grade is not None:
            pairs.append((entry, grade))
    n_pairs = len(pairs)
    pairs = _dedupe_pairs(pairs)

    bins: List[Dict[str, Any]] = []
    for lo, hi in _CALIBRATION_BINS:
        rows = [(e, g) for e, g in pairs
                if (c := _confidence(e)) is not None
                and (lo <= c < hi or (hi == 1.0 and c == 1.0))]
        correct = sum(1 for _e, g in rows if g.get("outcome") == "correct")
        incorrect = sum(1 for _e, g in rows if g.get("outcome") == "incorrect")
        bins.append({
            "lo": lo, "hi": hi, "label": f"{lo:.1f}-{hi:.1f}",
            "n": len(rows), "correct": correct, "incorrect": incorrect,
            "neutral": len(rows) - correct - incorrect,
            "mean_confidence": _round(_mean([_confidence(e) for e, _g in rows])),
            "accuracy": _round(correct / (correct + incorrect))
                        if (correct + incorrect) else None,
            "brier": _round(_mean([g["brier"] for _e, g in rows
                                   if g.get("brier") is not None])),
        })

    correct = sum(1 for _e, g in pairs if g.get("outcome") == "correct")
    incorrect = sum(1 for _e, g in pairs if g.get("outcome") == "incorrect")
    return {
        "horizon": horizon,
        "n_entries": len(entries or []),
        "n_graded": len(pairs),
        "n": len(pairs),
        "n_duplicates_collapsed": n_pairs - len(pairs),
        "n_with_confidence": sum(1 for e, _g in pairs if _confidence(e) is not None),
        "correct": correct, "incorrect": incorrect,
        "neutral": len(pairs) - correct - incorrect,
        "accuracy": _round(correct / (correct + incorrect))
                    if (correct + incorrect) else None,
        "brier": _round(_mean([g["brier"] for _e, g in pairs
                               if g.get("brier") is not None])),
        "mean_confidence": _round(_mean([_confidence(e) for e, _g in pairs
                                         if _confidence(e) is not None])),
        "mean_signed_excess": _round(_mean([g.get("signed_excess")
                                            for _e, g in pairs])),
        "bins": bins,
        "by_model": _breakdown(pairs, "model"),
        "by_tier": _breakdown(pairs, "tier"),
        "by_action": _breakdown(pairs, "action"),
    }


# ---------------------------------------------------------------------------
# Mistake taxonomy (rule-based, auditable)
# ---------------------------------------------------------------------------
MISTAKE_TAXONOMY: Dict[str, str] = {
    "thesis_wrong": "The underlying thesis was wrong: the stock moved "
                    "materially against the decision for reasons the thesis "
                    "did not survive. Re-examine the thesis, not the trigger.",
    "timing": "Direction eventually right, timing wrong: incorrect at this "
              "horizon but correct at a longer one. The entry/exit was early "
              "or late, not necessarily misjudged.",
    "sizing": "Position size turned a wrong call into an outsized loss "
              "(weight above the 10% approval threshold). The sizing "
              "rationale, not just the thesis, needs review.",
    "stale_data": "The decision rested on stale evidence (old citation or "
                  "flagged data age). Freshness checks should have caught it.",
    "single_source": "A confident news-driven decision on a single cited "
                     "source with no corroboration. Phase 0 corroboration "
                     "exists precisely to prevent this.",
    "overreaction_news": "Sold/vetoed on news and the stock then "
                         "outperformed strongly — the headline was priced, "
                         "exaggerated, or both. Demand corroboration and "
                         "magnitude before acting.",
    "underreaction_news": "Held through news and the stock then "
                          "underperformed strongly — the headline mattered "
                          "more than the decision credited.",
    "regime_misread": "A market-wide move was read as stock-specific: the "
                      "benchmark moved about as much as the stock, so the "
                      "excess was small while the absolute move was large.",
    "benchmark_drift": "The verdict flips with the benchmark (excess vs SPY "
                       "and vs equal-weight disagree in sign): the decision "
                       "was really a benchmark/sector call, not a stock call.",
}


def classify_mistake(entry: Dict[str, Any],
                     grade: Optional[Dict[str, Any]]) -> Optional[str]:
    """Rule-based mistake class for an incorrect grade, else None.

    Correct and neutral decisions are not mistakes and return None. Rules
    run most-specific first (stale evidence and benchmark artefacts before
    blaming the thesis); every rule reads only fields already on the entry
    or grade, so the classification can be re-derived by hand."""
    if not grade or grade.get("outcome") != "incorrect":
        return None
    scores = entry.get("scores") or {}
    citations = entry.get("citations") or []
    confidence = _confidence(entry)
    excess = _float_or_none(grade.get("excess")) or 0.0
    action = str(entry.get("action") or "").lower()
    _direction, sign = direction_for_action(action)
    entry_day = _entry_date(entry)

    # Stale evidence: explicit flag/age, or every citation is old.
    age = _float_or_none(scores.get("data_age_days", scores.get("stale_days")))
    if scores.get("stale") or (age is not None and age > 3):
        return "stale_data"
    cite_days = [_parse_date(c.get("published_at")) for c in citations
                 if isinstance(c, dict)]
    cite_days = [d for d in cite_days if d is not None]
    if entry_day and cite_days and all((entry_day - d).days > 7 for d in cite_days):
        return "stale_data"

    # Benchmark artefact: the two excesses disagree about the sign.
    ex_spy = _float_or_none(grade.get("excess_vs_spy"))
    ex_ew = _float_or_none(grade.get("excess_vs_equal_weight"))
    if (ex_spy is not None and ex_ew is not None
            and ex_spy * ex_ew < 0 and min(abs(ex_spy), abs(ex_ew)) > NEUTRAL_BAND):
        return "benchmark_drift"

    # Timing: wrong here, right at a longer horizon already graded.
    horizon = grade.get("horizon_days")
    for h, other in _grade_items(entry):
        if horizon is not None and h > int(horizon) and other.get("outcome") == "correct":
            return "timing"

    # News over/under-reaction: large excess against an avoid/hold decision
    # that was taken on cited news.
    if citations and sign < 0 and excess >= 0.05:
        return "overreaction_news"
    if citations and action in ("hold", "hold_pending_corroboration") and excess <= -0.05:
        return "underreaction_news"

    # Regime: benchmark did most of the moving.
    spy = _float_or_none(grade.get("spy_return"))
    symbol_ret = _float_or_none(grade.get("symbol_return"))
    if (spy is not None and symbol_ret is not None and abs(spy) >= 0.05
            and (spy > 0) == (symbol_ret > 0) and abs(excess) < abs(spy) / 2):
        return "regime_misread"

    # Sizing: oversized position (above Frank's 10% approval weight).
    weight = _float_or_none(scores.get("weight"))
    if weight is not None and weight > 0.10:
        return "sizing"

    # Single source: confident, news-driven, one citation, no corroboration.
    if (len(citations) <= 1 and entry.get("source") in ("claude", "news", "model")
            and (confidence is None or confidence >= 0.6)):
        return "single_source"

    return "thesis_wrong"


# ---------------------------------------------------------------------------
# Weekly post-mortem
# ---------------------------------------------------------------------------
def _decision_brief(entry: Dict[str, Any], grade: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": entry.get("id"), "symbol": entry.get("symbol"),
        "action": entry.get("action"), "at": entry.get("at"),
        "horizon_days": grade.get("horizon_days"),
        "outcome": grade.get("outcome"),
        "signed_excess": grade.get("signed_excess"),
        "excess": grade.get("excess"),
        "confidence": _confidence(entry),
        "mistake_class": grade.get("mistake_class") or classify_mistake(entry, grade),
        "thesis": str(entry.get("thesis") or "")[:200],
    }


def _post_mortem_model() -> Tuple[str, Optional[str]]:
    """(tier, model) for the post_mortem task via llm.py routing.

    llm.TASK_TIER pins post_mortem=high; resolved_model_for_task names what
    will actually run under the configured provider. Best-effort: learning
    stays usable (and pure) if llm cannot be imported."""
    try:
        import llm  # local import: env lookup only, no network
        return llm.tier_for_task("post_mortem"), llm.resolved_model_for_task("post_mortem")
    except Exception:
        return "high", None


def weekly_post_mortem(entries: Sequence[Dict[str, Any]], week_start: Any,
                       llm_call: Optional[Callable[[str], Any]] = None,
                       *, horizon: Optional[int] = None) -> Dict[str, Any]:
    """Post-mortem for decisions taken in [week_start, week_start + 7 days).

    Returns {week, week_start, week_end, n_decisions, n_graded, calibration,
    mistakes, worst, best, narrative, narrative_source, model, tier}.

    The numbers are computed here, deterministically. If ``llm_call`` is
    given it is called once with a prompt containing exactly those numbers
    and instructed to use no others; temperature 0 is the caller's job
    (the routed model/tier — post_mortem = high — are reported in the
    result so the caller can wire the right call). If the LLM call fails or
    returns nothing usable, the deterministic template narrative is used
    and ``narrative_source`` says so. No number in either narrative is
    invented: the template interpolates only computed values, and the LLM
    prompt carries only computed values."""
    start = _parse_date(week_start)
    if start is None:
        raise ValueError(f"week_start is not a date: {week_start!r}")
    end = start + timedelta(days=7)
    in_week = [e for e in entries or []
               if (d := _entry_date(e)) is not None and start <= d < end]
    # n_decisions below stays the record count; graded aggregates collapse
    # duplicate predictions (shared verdict, two portfolios) to one sample.
    graded = _dedupe_pairs([(e, g) for e in in_week
                            if (g := _selected_grade(e, horizon)) is not None])

    mistakes: Dict[str, int] = {}
    for entry, grade in graded:
        cls = grade.get("mistake_class") or classify_mistake(entry, grade)
        if cls:
            mistakes[cls] = mistakes.get(cls, 0) + 1
    ranked = sorted(graded, key=lambda eg: eg[1].get("signed_excess") or 0.0)
    worst = [_decision_brief(e, g) for e, g in ranked[:3]]
    best = [_decision_brief(e, g) for e, g in reversed(ranked[-3:])]
    cal = calibration([e for e, _g in graded], horizon=horizon)
    tier, model = _post_mortem_model()

    result: Dict[str, Any] = {
        "week": start.isoformat(),
        "week_start": start.isoformat(),
        "week_end": (end - timedelta(days=1)).isoformat(),
        "n_decisions": len(in_week),
        "n_graded": len(graded),
        "calibration": cal,
        "mistakes": dict(sorted(mistakes.items(), key=lambda kv: (-kv[1], kv[0]))),
        "worst": worst, "best": best,
        "model": model, "tier": tier,
        "narrative": "", "narrative_source": "template",
    }

    if not graded:
        result["narrative"] = (
            f"Week of {start.isoformat()}: {len(in_week)} decision(s) recorded, "
            "none graded yet. No conclusions can be drawn until horizons mature.")
        return result

    acc = cal["accuracy"]
    acc_txt = f"{acc:.0%} accuracy on decisive grades" if acc is not None else "no decisive grades"
    brier_txt = f"Brier {cal['brier']:.3f}" if cal["brier"] is not None else "no Brier score (no confidences)"
    top_mistake = (f" Most common mistake: {max(mistakes, key=mistakes.get)} "
                   f"({max(mistakes.values())})." if mistakes else " No mistakes classified.")
    worst_txt = (f" Worst: {worst[0]['action']} {worst[0]['symbol']} "
                 f"({worst[0]['signed_excess']:+.1%} signed excess at "
                 f"{worst[0]['horizon_days']}d)." if worst else "")
    best_txt = (f" Best: {best[0]['action']} {best[0]['symbol']} "
                f"({best[0]['signed_excess']:+.1%} signed excess at "
                f"{best[0]['horizon_days']}d)." if best else "")
    template = (f"Week of {start.isoformat()}: {len(graded)} graded decision(s) "
                f"of {len(in_week)} recorded; {acc_txt}; {brier_txt}."
                f"{top_mistake}{worst_txt}{best_txt}")

    if llm_call is None:
        result["narrative"] = template
        return result

    facts = {k: result[k] for k in ("week", "n_decisions", "n_graded",
                                     "calibration", "mistakes", "worst", "best")}
    prompt = (
        "Write a short weekly post-mortem for a paper-trading agent from the "
        "JSON facts below. Use ONLY numbers present in the facts; do not "
        "invent figures, causes, or market events. Name the most common "
        "mistake class and the worst/best decisions if present, and state "
        "what to watch next week. (Model routing: post_mortem task, "
        f"tier={tier}, model={model}; caller sets temperature 0.)\n\n"
        + json.dumps(facts, indent=2, default=str))
    try:
        reply = llm_call(prompt)
        text = reply if isinstance(reply, str) else (
            (reply or {}).get("narrative") or (reply or {}).get("text") or "")
        text = str(text).strip()
        if not text:
            raise ValueError("empty LLM narrative")
        result["narrative"], result["narrative_source"] = text, "llm"
    except Exception as exc:  # never lose the deterministic facts to a model error
        result["narrative"] = template
        result["narrative_source"] = "template_fallback"
        result["llm_error"] = f"{type(exc).__name__}: {exc}"[:200]
    return result


# ---------------------------------------------------------------------------
# Tier A memory retrieval
# ---------------------------------------------------------------------------
def _lesson(entry: Dict[str, Any], grade: Dict[str, Any]) -> str:
    cls = grade.get("mistake_class") or classify_mistake(entry, grade)
    if cls:
        return f"lesson ({cls}): {MISTAKE_TAXONOMY[cls]}"
    if grade.get("outcome") == "correct":
        return ("lesson: this call was right at its horizon — repeat only with "
                "evidence of the same quality, not on the symbol alone.")
    return "lesson: outcome was neutral; it neither validates nor refutes the thesis."


def retrieve_memories(entries: Sequence[Dict[str, Any]], *,
                      symbol: Optional[str] = None,
                      action: Optional[str] = None,
                      features: Optional[Dict[str, Any]] = None,
                      k: int = 5) -> List[str]:
    """Tier A: formatted lines for the most relevant past GRADED decisions.

    Ordering: same symbol first, then same action / same mistake class,
    then other feature overlap (model, tier, thesis keywords), most recent
    breaking ties. ``features`` may carry symbol/action/mistake_class/model/
    tier/keywords to match against. Ungraded decisions are never retrieved:
    an ungraded memory is an anecdote, not evidence."""
    if k <= 0:
        return []
    feats = dict(features or {})
    want_symbol = symbol or feats.get("symbol")
    want_action = action or feats.get("action")
    want_mistake = feats.get("mistake_class")
    keywords = [str(w).lower() for w in (feats.get("keywords") or []) if str(w).strip()]

    scored = []
    for entry in entries or []:
        grade = _selected_grade(entry)
        if grade is None:
            continue
        cls = grade.get("mistake_class") or classify_mistake(entry, grade)
        same_symbol = bool(want_symbol and entry.get("symbol") == want_symbol)
        same_action = bool(want_action and entry.get("action") == want_action)
        same_mistake = bool(want_mistake and cls == want_mistake)
        score = (100 if same_symbol else 0) + (40 if same_mistake else 0) \
            + (30 if same_action else 0)
        if feats.get("model") and entry.get("model") == feats["model"]:
            score += 5
        if feats.get("tier") and entry.get("tier") == feats["tier"]:
            score += 5
        thesis_l = str(entry.get("thesis") or "").lower()
        score += 3 * sum(1 for w in keywords if w in thesis_l)
        day = _entry_date(entry) or date.min
        scored.append(((same_symbol, same_action or same_mistake, score, day),
                       entry, grade, cls))
    scored.sort(key=lambda row: row[0], reverse=True)
    # One memory per unique prediction: the same shared verdict journaled
    # by two portfolios must not fill two prompt slots with one lesson.
    unique_scored = []
    seen_keys = set()
    for row in scored:
        key = _prediction_key(row[1])
        if key not in seen_keys:
            seen_keys.add(key)
            unique_scored.append(row)

    lines: List[str] = []
    for _key, entry, grade, cls in unique_scored[:k]:
        day = _entry_date(entry)
        conf = _confidence(entry)
        conf_txt = f", conf {conf:.2f}" if conf is not None else ""
        bench = grade.get("primary_benchmark") or "absolute"
        excess = grade.get("excess")
        excess_txt = (f"excess vs {bench} {excess:+.1%}" if excess is not None
                      else "excess unknown")
        thesis = str(entry.get("thesis") or "").strip()[:160]
        lines.append(
            f"- {day.isoformat() if day else 'date unknown'} "
            f"{entry.get('symbol') or '?'} {entry.get('action') or '?'}"
            f"{conf_txt}: {grade.get('horizon_days')}d {excess_txt}, "
            f"outcome {grade.get('outcome')}"
            f"{f' ({cls})' if cls else ''}; thesis: {thesis}; "
            f"{_lesson(entry, grade)}")
    return lines


# ---------------------------------------------------------------------------
# Tier B/C parameter adaptation guardrails
# ---------------------------------------------------------------------------
def _graded_pairs(entries: Sequence[Dict[str, Any]]
                  ) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Graded (entry, grade) pairs, one per unique prediction — the
    min-samples gate and shadow evaluation must not reach their sample
    counts on the same shared verdict recorded by two portfolios."""
    return _dedupe_pairs([(e, g) for e in entries or []
                          if (g := _selected_grade(e)) is not None])


def _proposal_id(name: str, current: Any, proposed: Any) -> str:
    blob = json.dumps({"name": name, "current": current, "proposed": proposed},
                      sort_keys=True, default=str).encode("utf-8")
    return "prop_" + hashlib.sha256(blob).hexdigest()[:16]


def propose_parameter_change(name: str, current: Any, proposed: Any,
                             graded_entries: Sequence[Dict[str, Any]],
                             min_samples: int = MIN_SAMPLES_DEFAULT,
                             *, rationale: str = "",
                             now: Any = None) -> Dict[str, Any]:
    """A parameter-change *proposal*. It can never approve or apply itself.

    Status is ``insufficient_samples`` below ``min_samples`` graded
    decisions, otherwise ``shadow`` (shadow-evaluate before anything else).
    ``awaiting_frank_approval`` is reachable only via ``shadow_evaluate``.
    There is no status, flag combination, or code path here that yields
    approved/applied: Frank's approval is an external, human act that this
    module records the need for but cannot perform."""
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1")
    if proposed == current:
        raise ValueError(f"proposed value for {name!r} equals current; nothing to propose")
    n = len(_graded_pairs(graded_entries))
    enough = n >= min_samples
    return {
        "id": _proposal_id(name, current, proposed),
        "name": name, "current": current, "proposed": proposed,
        "rationale": rationale,
        "n_graded": n, "min_samples": int(min_samples),
        "status": "shadow" if enough else "insufficient_samples",
        "learning_tier": "B_validated_parameter",
        "approval_tier": "C_frank_approval_required",
        "requires_frank_approval": True,
        "frank_approved": False,
        "approved": False,
        "applied": False,
        "self_approved": False,
        "auto_apply": False,
        "created_at": (now.isoformat() if isinstance(now, (datetime, date))
                       else now),
        "next_step": ("shadow_evaluate against graded history, then put the "
                      "result to Frank; do not apply" if enough else
                      f"collect {min_samples - n} more graded decision(s); "
                      "do not adapt on this sample"),
    }


def _metrics(rows: List[Tuple[Dict[str, Any], Dict[str, Any], float]]
             ) -> Dict[str, Any]:
    """rows: (entry, grade, scale) — scale shrinks a decision's signed
    excess under a sizing cap; 1.0 = as actually taken."""
    correct = sum(1 for _e, g, _s in rows if g.get("outcome") == "correct")
    incorrect = sum(1 for _e, g, _s in rows if g.get("outcome") == "incorrect")
    scaled = [(g.get("signed_excess") or 0.0) * s for _e, g, s in rows]
    return {
        "n": len(rows), "correct": correct, "incorrect": incorrect,
        "accuracy": _round(correct / (correct + incorrect))
                    if (correct + incorrect) else None,
        "mean_signed_excess": _round(_mean(scaled)),
        "total_signed_excess": _round(sum(scaled)) if scaled else None,
    }


def shadow_evaluate(proposal: Dict[str, Any],
                    entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare would-be vs actual for a proposal, on graded history only.

    Simulable parameter families (anything else is honestly reported as
    not simulable from the journal alone, and stays in shadow):
      * confidence threshold (name contains "confidence"): would-be keeps
        only decisions at/above the proposed confidence; actual keeps those
        at/above the current one. Excluded decisions are reported too —
        a filter that only removes winners is visible here.
      * sizing/weight cap (name contains "weight", "sizing" or
        "position"): would-be scales each decision's signed excess by
        cap/weight when its recorded weight exceeds the proposed cap
        (an approximation: signed excess is a return, not P&L).

    The returned dict embeds an updated proposal copy. Its status becomes
    ``awaiting_frank_approval`` only when samples suffice, the change is
    simulable, and would-be is not worse than actual on mean signed
    excess — and even then ``approved``/``applied`` stay False. Shadow
    evaluation never mutates the input proposal or any live parameter."""
    pairs = _graded_pairs(entries)
    name = str(proposal.get("name") or "")
    name_l = name.lower()
    min_samples = int(proposal.get("min_samples") or MIN_SAMPLES_DEFAULT)
    current = _float_or_none(proposal.get("current"))
    proposed = _float_or_none(proposal.get("proposed"))

    actual = would_be = excluded = None
    simulable, note = False, ""
    if current is not None and proposed is not None and "confidence" in name_l:
        usable = [(e, g) for e, g in pairs if _confidence(e) is not None]
        actual = _metrics([(e, g, 1.0) for e, g in usable
                           if _confidence(e) >= current])
        kept = [(e, g) for e, g in usable if _confidence(e) >= proposed]
        would_be = _metrics([(e, g, 1.0) for e, g in kept])
        excluded = _metrics([(e, g, 1.0) for e, g in usable
                             if _confidence(e) < proposed])
        simulable, note = True, "confidence filter replayed over graded decisions"
    elif current is not None and proposed is not None and any(
            tok in name_l for tok in ("weight", "sizing", "position")):
        usable = [(e, g) for e, g in pairs
                  if _float_or_none((e.get("scores") or {}).get("weight"))]
        actual = _metrics([(e, g, 1.0) for e, g in usable])
        would_be = _metrics([
            (e, g, min(1.0, proposed / _float_or_none(e["scores"]["weight"])))
            for e, g in usable])
        simulable, note = True, "sizing cap replayed; signed excess scaled by cap/weight"
    else:
        note = ("parameter family not simulable from the journal alone; "
                "needs an offline backtest before it can leave shadow")

    n = len(pairs)
    delta = None
    if actual and would_be and actual["mean_signed_excess"] is not None \
            and would_be["mean_signed_excess"] is not None:
        delta = _round(would_be["mean_signed_excess"] - actual["mean_signed_excess"])

    if n < min_samples:
        status, verdict = "insufficient_samples", "blocked_insufficient_samples"
    elif not simulable or delta is None:
        status, verdict = "shadow", "not_simulable_from_journal"
    elif delta >= 0:
        status, verdict = "awaiting_frank_approval", "shadow_not_worse_than_actual"
    else:
        status, verdict = "shadow", "shadow_worse_than_actual_do_not_propose"

    updated = copy.deepcopy(proposal)
    updated.update({"status": status, "n_graded": n,
                    "requires_frank_approval": True, "frank_approved": False,
                    "approved": False, "applied": False, "self_approved": False,
                    "auto_apply": False})
    return {
        "proposal_id": proposal.get("id"), "name": name,
        "current": proposal.get("current"), "proposed": proposal.get("proposed"),
        "n_graded": n, "min_samples": min_samples,
        "simulable": simulable, "note": note,
        "actual": actual, "would_be": would_be, "excluded": excluded,
        "delta_mean_signed_excess": delta,
        "status": status, "verdict": verdict,
        "requires_frank_approval": True,
        "frank_approved": False, "approved": False, "applied": False,
        "proposal": updated,
    }


def rollback_record(proposal: Dict[str, Any], *, reason: str = "",
                    now: Any = None) -> Dict[str, Any]:
    """Revert instruction for a proposal: restore ``current``, verify, log.

    A record, not an execution — like the proposal itself, executing it is
    a human act requiring Frank's approval. If the proposal was never
    applied (the only state this module can produce), the rollback is a
    no-op safeguard and says so."""
    was_applied = bool(proposal.get("applied"))
    return {
        "proposal_id": proposal.get("id"), "name": proposal.get("name"),
        "revert_from": proposal.get("proposed"),
        "revert_to": proposal.get("current"),
        "reason": reason,
        "status": "rollback_proposed",
        "requires_frank_approval": True,
        "frank_approved": False, "approved": False, "applied": False,
        "was_applied": was_applied,
        "instruction": (
            f"Set {proposal.get('name')} back to {proposal.get('current')!r} "
            f"(from {proposal.get('proposed')!r}), verify the live value, and "
            "log the revert against this proposal id."
            + ("" if was_applied else
               " Note: this proposal was never applied by learning.py, so "
               "the revert is a no-op safeguard unless it was applied "
               "outside this module.")),
        "steps": [
            "Confirm Frank's approval to roll back.",
            f"Restore {proposal.get('name')} = {proposal.get('current')!r} "
            "in the live config.",
            "Verify the live value reads back as restored.",
            "Record the rollback (proposal id, reason, timestamp) in the journal.",
        ],
        "created_at": (now.isoformat() if isinstance(now, (datetime, date))
                       else now),
    }
