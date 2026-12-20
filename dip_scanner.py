"""
dip_scanner.py — Phase 1 dip-buying scanner (paper trading only).

Frank's decisions this encodes (Dec 20, 2026):
  * Buy quality names that drop in a BROAD market selloff — not names
    falling on their own news.
  * Thesis-breaking news means NO dip buy, ever (veto, journaled).
  * A single alarming headline with no corroboration is a hold/pass
    pending corroboration, never a trade (evidence.corroboration).
  * Any proposed trade over APPROVAL_WEIGHT (10%) of the portfolio is
    returned as awaiting_approval for Frank; it is not executed here.
  * Idle cash funding these buys comes from the T-bill sweep
    (cash_sweep.plan_deploy_for_dip sells SGOV/BIL to fund a dip buy).
  * Cost cap CA$25/mo: this scanner has NO scheduler of its own. It is a
    pure function the existing 12:30 / 15:45 ET runs call with data they
    already fetched.

Pure and injectable: candidates/market arrive as plain dicts, no network,
no broker, no clock dependence beyond an injectable `today`/`at`. Every
candidate that TRIGGERS (drop threshold met) produces a decision —
dip_buy, dip_pass, dip_veto or awaiting_approval — and every decision
carries an evidence.journal_entry (citations, prediction, horizon,
confidence, sizing rationale, rejected alternatives, model/tier) so
Phase 1 grading can score passes and vetoes, not just buys. Candidates
that do not trigger produce no decision: journaling the whole universe
twice a day would bury the signal.

This module never places an order. Callers execute dip_buy decisions on
the paper account and route awaiting_approval to Frank.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import evidence

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DipConfig:
    min_quality_pct: float = 0.70        # quality percentile gate, 0..1 (rulebook scale)
    drop_trigger_pct: float = 0.03       # intraday fall (magnitude) that counts as a dip
    drop_trigger_sigmas: float = 2.0     # ...or this many of the stock's own daily sigmas
    trigger_mode: str = "both"           # both | either | pct | sigmas
    market_down_threshold: float = -0.01  # SPY day change at/below this = broad selloff
    base_weight: float = 0.04            # sizing anchor before depth/vol scaling
    reference_daily_vol: float = 0.02    # vol at which the inverse-vol scale is 1.0
    max_position_weight: float = 0.08    # cap on the resulting position (and the trade)
    max_dip_buys_per_run: int = 3
    cooldown_days: int = 5               # no repeat dip buy of a symbol inside this window
    min_momentum_12_1: float = 0.0       # trend must be intact: momentum strictly above this
    max_excess_drop: float = 0.10        # fall vs SPY beyond this = idiosyncratic, pass
    approval_weight: float = evidence.APPROVAL_WEIGHT  # > this share needs Frank
    require_corroboration_for_alarm: bool = True
    horizon_days: int = 20               # prediction horizon written to the journal

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_quality_pct <= 1.0:
            raise ValueError("min_quality_pct must be in [0, 1]")
        if self.drop_trigger_pct <= 0 or self.drop_trigger_sigmas <= 0:
            raise ValueError("drop triggers must be positive")
        if self.trigger_mode not in ("both", "either", "pct", "sigmas"):
            raise ValueError("trigger_mode must be both|either|pct|sigmas")
        if self.market_down_threshold > 0:
            raise ValueError("market_down_threshold must be <= 0")
        if not 0.0 < self.max_position_weight <= 1.0 or self.base_weight <= 0:
            raise ValueError("weights must be positive, max_position_weight in (0, 1]")
        if self.max_dip_buys_per_run < 0 or self.cooldown_days < 0:
            raise ValueError("counts must be non-negative")
        if self.reference_daily_vol <= 0 or self.max_excess_drop <= 0:
            raise ValueError("reference_daily_vol and max_excess_drop must be positive")
        if not 0.0 < self.approval_weight <= 1.0:
            raise ValueError("approval_weight must be in (0, 1]")


# ---------------------------------------------------------------------------
# Drop classification from citations (conservative, keyword/source based)
# ---------------------------------------------------------------------------
# Phrases that, if true, break the investment thesis. Deliberately narrow:
# a false veto costs a missed dip; a false buy into fraud costs the position.
_THESIS_BREAKING = [
    r"fraud", r"bankrupt", r"chapter 11", r"restat\w+ (its )?(earnings|results|financials)",
    r"sec investigation", r"doj investigation", r"criminal (probe|investigation|charges)",
    r"withdraw\w* (its )?(guidance|outlook)", r"cut\w* (its )?(full[- ]year )?guidance",
    r"guidance cut", r"profit warning", r"default\w* on (its )?debt", r"going concern",
    r"accounting (probe|investigation|irregularit\w*)", r"delist\w*", r"trading halt",
    r"ceo (resign\w*|steps down|ousted) amid", r"dividend (cut|suspend\w*)",
]
# Alarming but not automatically thesis-breaking: hold pending a thesis read.
_ALARMING = [
    r"downgrad\w*", r"miss\w* (earnings|estimates|expectations)", r"earnings miss",
    r"lawsuit", r"sued", r"probe", r"investigation", r"recall", r"warn\w*",
    r"slash\w* (its )?(forecast|outlook|price target)", r"price target cut",
    r"short seller", r"resign\w*", r"layoffs", r"data breach",
]
_THESIS_RE = [re.compile(r"\b(?:" + p + r")\w*\b", re.I) for p in _THESIS_BREAKING]
_ALARM_RE = [re.compile(r"\b(?:" + p + r")\w*\b", re.I) for p in _ALARMING]


def _signals(articles: Sequence[Dict[str, Any]], patterns) -> List[str]:
    found: List[str] = []
    for a in articles or []:
        text = f"{a.get('headline') or ''} {a.get('summary') or ''}"
        for pat in patterns:
            m = pat.search(text)
            if m and m.group(0).lower() not in found:
                found.append(m.group(0).lower())
    return found


def classify_drop(articles: Sequence[Dict[str, Any]], day_change: Optional[float],
                  spy_day_change: Optional[float],
                  volume_ratio: Optional[float] = None) -> Dict[str, Any]:
    """Market-driven vs idiosyncratic vs thesis-breaking, from citations.

    Keyword/source based and conservative: thesis-breaking phrases are
    reported as signals, and `corroboration` (evidence.corroboration —
    second independent source, or price/volume confirmation) says whether
    they may be acted on. A signal without corroboration is a reason to
    pass and wait, not to veto or to buy.
    """
    arts = evidence.normalize_articles(list(articles or []))
    thesis_signals = _signals(arts, _THESIS_RE)
    alarming_signals = [s for s in _signals(arts, _ALARM_RE) if s not in thesis_signals]
    corr = evidence.corroboration(arts, day_change=day_change, volume_ratio=volume_ratio)
    excess = None if (day_change is None or spy_day_change is None) else day_change - spy_day_change
    market_down = spy_day_change is not None and spy_day_change <= -0.01

    if thesis_signals:
        classification = "thesis_breaking"
        reason = f"thesis-breaking signal(s) in citations: {', '.join(thesis_signals)}"
    elif alarming_signals:
        classification = "idiosyncratic"
        reason = f"company-specific alarming signal(s): {', '.join(alarming_signals)}"
    elif market_down and excess is not None and excess >= -0.02:
        classification = "market_driven"
        reason = (f"falling with the market (SPY {spy_day_change:+.1%}, "
                  f"excess {excess:+.1%}); no alarming citations")
    elif excess is not None and excess < -0.02:
        classification = "idiosyncratic"
        reason = f"underperforming SPY by {-excess:.1%} with no market explanation in citations"
    elif market_down:
        classification = "market_driven"
        reason = f"broad selloff (SPY {spy_day_change:+.1%}); no alarming citations"
    else:
        classification = "unclear"
        reason = "no broad selloff and no alarming citations; drop unexplained"

    return {
        "classification": classification,
        "alarming": bool(thesis_signals or alarming_signals),
        "thesis_breaking_signals": thesis_signals,
        "alarming_signals": alarming_signals,
        "excess_drop": None if excess is None else round(excess, 6),
        "market_down": market_down,
        "corroboration": corr,
        "citations": [evidence.citation_of(a) for a in arts],
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _quality_pct(value: Any) -> Optional[float]:
    """Quality percentile on the rulebook 0..1 scale; a 0..100 value from a
    caller that thinks in percents is normalised rather than misread."""
    if value is None:
        return None
    q = float(value)
    if q > 1.0:
        q /= 100.0
    return max(0.0, min(1.0, q))


def _days_since_bought(recently_bought: Any, symbol: str, today: date) -> Optional[int]:
    """Days since the last dip buy of `symbol`, or None if not bought.
    Accepts {symbol: date|datetime|ISO str|int days ago} or a plain
    iterable of symbols (treated as bought today)."""
    if not recently_bought:
        return None
    if isinstance(recently_bought, Mapping):
        if symbol not in recently_bought:
            return None
        v = recently_bought[symbol]
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return int(v)
        if isinstance(v, datetime):
            return (today - v.date()).days
        if isinstance(v, date):
            return (today - v).days
        try:
            return (today - date.fromisoformat(str(v)[:10])).days
        except ValueError:
            return 0  # unparseable = assume recent; cooldown is the safe side
    return 0 if symbol in set(recently_bought) else None


def _triggered(drop_pct: float, drop_sigmas: Optional[float], cfg: DipConfig) -> bool:
    pct_hit = drop_pct >= cfg.drop_trigger_pct
    sigma_hit = drop_sigmas is not None and drop_sigmas >= cfg.drop_trigger_sigmas
    if cfg.trigger_mode == "pct":
        return pct_hit
    if cfg.trigger_mode == "sigmas":
        return sigma_hit
    if cfg.trigger_mode == "either":
        return pct_hit or sigma_hit
    return pct_hit and sigma_hit  # both: meaningful in % AND in own-vol terms


def _proposed_weight(drop_pct: float, daily_vol: Optional[float],
                     current_weight: float, cfg: DipConfig) -> tuple:
    """Depth- and inverse-vol-scaled size, capped. Returns (weight, rationale).
    Deeper drop -> larger (capped scale); wilder stock -> smaller."""
    depth_scale = max(0.5, min(1.5, drop_pct / cfg.drop_trigger_pct))
    vol = daily_vol if (daily_vol and daily_vol > 0) else cfg.reference_daily_vol
    vol_scale = max(0.5, min(1.5, cfg.reference_daily_vol / vol))
    raw = cfg.base_weight * depth_scale * vol_scale
    room = max(0.0, cfg.max_position_weight - current_weight)
    weight = round(min(raw, cfg.max_position_weight, room), 6)
    rationale = (f"base {cfg.base_weight:.1%} x depth scale {depth_scale:.2f} "
                 f"(drop {drop_pct:.1%} vs {cfg.drop_trigger_pct:.1%} trigger) "
                 f"x inverse-vol scale {vol_scale:.2f} (daily vol {vol:.1%} vs "
                 f"{cfg.reference_daily_vol:.1%} reference) = {raw:.1%}, capped at "
                 f"max position {cfg.max_position_weight:.1%} "
                 f"(current {current_weight:.1%}, room {room:.1%}) -> {weight:.1%}")
    return weight, rationale


# ---------------------------------------------------------------------------
# Scanner
# ---------------------------------------------------------------------------
def scan(candidates: Sequence[Dict[str, Any]], market: Optional[Dict[str, Any]],
         config: Optional[DipConfig] = None,
         recently_bought: Union[Mapping[str, Any], Iterable[str], None] = None,
         *, model: str = "", tier: str = "",
         today: Optional[date] = None,
         at: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """One dip-scan pass over `candidates` in a (possibly) down market.

    candidates: [{symbol, price, prev_close, day_change, daily_vol,
                  quality_pct, momentum_12_1, articles,
                  thesis_breaking: bool|None, current_weight,
                  volume_ratio?}]
    market: {spy_day_change, as_of?}
    recently_bought: {symbol: last dip-buy date / days ago} or symbols.

    Returns one decision per TRIGGERED candidate, in input order. Only
    dip_buy decisions may be executed (paper); awaiting_approval goes to
    Frank first. When more names qualify than max_dip_buys_per_run, the
    highest-quality / deepest qualifying names win the slots and the rest
    are dip_pass — ranked, never first-come.
    """
    cfg = config or DipConfig()
    today = today or (at.date() if at else date.today())
    at = at or datetime.now(timezone.utc)
    spy = (market or {}).get("spy_day_change")
    market_down = spy is not None and float(spy) <= cfg.market_down_threshold

    decisions: List[Dict[str, Any]] = []
    buyable: List[int] = []  # indexes into decisions awaiting slot allocation

    for cand in candidates or []:
        symbol = str(cand.get("symbol") or "").upper()
        if not symbol:
            continue
        day_change = cand.get("day_change")
        if day_change is None and cand.get("price") and cand.get("prev_close"):
            day_change = float(cand["price"]) / float(cand["prev_close"]) - 1.0
        if day_change is None:
            continue  # no quote: unknown, never a trigger dressed up as one
        day_change = float(day_change)
        drop_pct = max(0.0, -day_change)
        daily_vol = cand.get("daily_vol")
        daily_vol = float(daily_vol) if daily_vol else None
        drop_sigmas = (drop_pct / daily_vol) if daily_vol else None
        if not _triggered(drop_pct, drop_sigmas, cfg):
            continue

        articles = evidence.normalize_articles(list(cand.get("articles") or []))
        cls = classify_drop(articles, day_change,
                            None if spy is None else float(spy),
                            volume_ratio=cand.get("volume_ratio"))
        quality = _quality_pct(cand.get("quality_pct"))
        momentum = cand.get("momentum_12_1")
        current_weight = float(cand.get("current_weight") or 0.0)
        thesis_breaking = cand.get("thesis_breaking")  # True | False | None
        days_since = _days_since_bought(recently_bought, symbol, today)

        trigger = {
            "day_change": round(day_change, 6),
            "drop_pct": round(drop_pct, 6),
            "drop_sigmas": None if drop_sigmas is None else round(drop_sigmas, 3),
            "daily_vol": daily_vol,
            "spy_day_change": None if spy is None else float(spy),
            "excess_drop": cls["excess_drop"],
            "quality_pct": quality,
            "momentum_12_1": momentum,
            "price": cand.get("price"),
            "prev_close": cand.get("prev_close"),
            "volume_ratio": cand.get("volume_ratio"),
            "current_weight": current_weight,
            "classification": cls["classification"],
            "days_since_last_dip_buy": days_since,
            "as_of": cand.get("as_of") or (market or {}).get("as_of"),
        }

        # Gate order: veto first (thesis-breaking is absolute), then the
        # market/quality/trend/cooldown gates, then news corroboration.
        action, reason = None, ""
        if thesis_breaking is True:
            action = "dip_veto"
            reason = "thesis-breaking news: dip buying vetoed, never buy into a broken thesis"
        elif spy is None:
            action, reason = "dip_pass", "market move unknown (no SPY quote); never dip-buy blind"
        elif not market_down:
            action = "dip_pass"
            reason = (f"not a broad selloff (SPY {float(spy):+.1%} vs "
                      f"{cfg.market_down_threshold:.1%} threshold); dip scanner stands down")
        elif quality is None:
            action, reason = "dip_pass", "quality percentile unknown; quality gate cannot be verified"
        elif quality < cfg.min_quality_pct:
            action = "dip_pass"
            reason = (f"quality percentile {quality:.0%} below "
                      f"{cfg.min_quality_pct:.0%} gate; only quality names are dip-bought")
        elif momentum is None or float(momentum) <= cfg.min_momentum_12_1:
            action = "dip_pass"
            reason = (f"long-term trend not intact (12-1 momentum "
                      f"{'unknown' if momentum is None else f'{float(momentum):+.1%}'}); "
                      f"a pullback only earns a buy while the trend is up")
        elif days_since is not None and days_since < cfg.cooldown_days:
            action = "dip_pass"
            reason = (f"cooldown: dip-bought {days_since} day(s) ago, "
                      f"inside the {cfg.cooldown_days}-day cooldown")
        elif cls["alarming"] and cfg.require_corroboration_for_alarm \
                and not cls["corroboration"]["corroborated"]:
            action = "dip_pass"
            reason = (f"alarming headline without corroboration "
                      f"({cls['corroboration']['reason']}): hold pending corroboration, "
                      f"do not buy into an unverified story")
        elif cls["thesis_breaking_signals"] and thesis_breaking is not False:
            # Corroborated (or corroboration not required) thesis-breaking
            # signals with no explicit clean thesis read: veto.
            action = "dip_veto"
            reason = (f"corroborated thesis-breaking signal(s) "
                      f"({', '.join(cls['thesis_breaking_signals'])}; "
                      f"{cls['corroboration']['reason']}): dip buying vetoed")
        elif cls["alarming"] and thesis_breaking is None:
            action = "dip_pass"
            reason = (f"corroborated alarming news ({cls['reason']}) with no thesis "
                      f"read yet; pass pending the scheduled review")
        elif cls["excess_drop"] is not None and cls["excess_drop"] < -cfg.max_excess_drop:
            action = "dip_pass"
            reason = (f"falling {-cls['excess_drop']:.1%} more than SPY — idiosyncratic, "
                      f"not a market dip; pass pending explanation")
        elif current_weight >= cfg.max_position_weight:
            action = "dip_pass"
            reason = (f"already at max position weight "
                      f"({current_weight:.1%} >= {cfg.max_position_weight:.1%}); no room to add")

        proposed, sizing = 0.0, "no trade proposed"
        if action is None:
            proposed, sizing = _proposed_weight(drop_pct, daily_vol, current_weight, cfg)
            if proposed <= 0:
                action, reason = "dip_pass", "sizing rounds to zero within the position cap"
            elif proposed > cfg.approval_weight or evidence.needs_approval(
                    thesis_breaking=False, weight=proposed):
                action = "awaiting_approval"
                reason = (f"quality name down {drop_pct:.1%} in a broad selloff "
                          f"(SPY {float(spy):+.1%}), but proposed trade {proposed:.1%} "
                          f"exceeds the {cfg.approval_weight:.0%} approval threshold; "
                          f"awaiting Frank's approval")
            else:
                action = "dip_buy"
                reason = (f"quality name (percentile {quality:.0%}, trend intact) down "
                          f"{drop_pct:.1%}"
                          + (f" ({drop_sigmas:.1f} daily sigmas)" if drop_sigmas else "")
                          + f" in a broad selloff (SPY {float(spy):+.1%}); "
                            f"{cls['classification'].replace('_', '-')} drop, no thesis break")
            if action in ("dip_buy", "awaiting_approval"):
                buyable.append(len(decisions))

        confidence = 0.55
        if quality is not None:
            confidence += 0.2 * (quality - cfg.min_quality_pct)
        if cls["classification"] == "market_driven":
            confidence += 0.1
        elif cls["classification"] in ("idiosyncratic", "thesis_breaking"):
            confidence -= 0.15
        confidence = round(max(0.3, min(0.85, confidence)), 3)
        prediction = (
            f"{symbol} recovers at least half of today's {drop_pct:.1%} drop within "
            f"{cfg.horizon_days} trading days as the broad selloff fades"
            if action in ("dip_buy", "awaiting_approval") else
            f"passing/vetoing {symbol} today beats dip-buying it over the next "
            f"{cfg.horizon_days} trading days")
        rejected = [
            "buy a full target weight immediately (dip size is capped; add only on a further trigger after cooldown)",
            "wait for the scheduled recalibration (the dip is the entry; the rulebook score has no pullback credit)",
        ] if action in ("dip_buy", "awaiting_approval") else [
            "dip-buy anyway (a gate above failed; the journal records which)",
            "sell/short on the drop (scanner only buys quality dips; exits belong to stops/news review)",
        ]

        journal = evidence.journal_entry(
            action=action, symbol=symbol,
            thesis=f"[paper] dip scan: {reason}. Classification: {cls['reason']}.",
            citations=articles, scores=trigger,
            predicted_outcome=prediction, horizon_days=cfg.horizon_days,
            confidence=confidence, sizing_rationale=sizing,
            rejected_alternatives=rejected, source="rules",
            model=model, tier=tier, at=at)

        decisions.append({
            "symbol": symbol,
            "action": action,
            "reason": reason,
            "trigger": trigger,
            "classification": cls,
            "corroboration": cls["corroboration"],
            "proposed_weight": proposed,
            "current_weight": current_weight,
            "resulting_weight": round(current_weight + proposed, 6),
            "prediction": prediction,
            "horizon_days": cfg.horizon_days,
            "confidence": confidence,
            "sizing_rationale": sizing,
            "rejected_alternatives": rejected,
            "model": model,
            "tier": tier,
            "journal": journal,
        })

    # Per-run cap: highest quality, then deepest (in sigmas) wins the slots.
    if len(buyable) > cfg.max_dip_buys_per_run:
        ranked = sorted(buyable, key=lambda i: (
            -(decisions[i]["trigger"]["quality_pct"] or 0.0),
            -(decisions[i]["trigger"]["drop_sigmas"] or 0.0),
            decisions[i]["symbol"]))
        for i in ranked[cfg.max_dip_buys_per_run:]:
            d = decisions[i]
            d["action"] = "dip_pass"
            d["reason"] = (f"qualified, but the per-run cap of "
                           f"{cfg.max_dip_buys_per_run} dip buy(s) was filled by "
                           f"higher-quality/deeper names; reconsider next run")
            d["proposed_weight"] = 0.0
            d["resulting_weight"] = d["current_weight"]
            d["sizing_rationale"] = "no trade proposed (per-run cap)"
            d["journal"] = evidence.journal_entry(
                action="dip_pass", symbol=d["symbol"],
                thesis=f"[paper] dip scan: {d['reason']}.",
                citations=d["classification"]["citations"], scores=d["trigger"],
                predicted_outcome=d["prediction"], horizon_days=cfg.horizon_days,
                confidence=d["confidence"], sizing_rationale=d["sizing_rationale"],
                rejected_alternatives=d["rejected_alternatives"], source="rules",
                model=model, tier=tier, at=at)
    return decisions
