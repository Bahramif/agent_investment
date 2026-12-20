"""
cash_sweep.py — Phase 1 T-bill cash sweep (paper trading only).

Frank's decision (Dec 20, 2026): idle cash is swept into a T-bill ETF —
SGOV by default, BIL as the alternative — instead of sitting uninvested,
while a cash reserve is kept back so dip buys (dip_scanner) can deploy
immediately. When a dip buy needs more than the reserve, swept shares
are sold to fund it (plan_deploy_for_dip).

Pure planning functions: they return what WOULD trade (whole shares,
never negative cash, no churn below a minimum amount) plus a
journal-ready rationale. They place no orders; the caller executes on
the paper account and journals the rationale. sweep_status() is the UI
read model that replaces the Phase 0 "T-bill sweep is Phase 1" text.

Like dip_scanner, this piggybacks the existing 12:30 / 15:45 ET runs —
no new scheduler, per the CA$25/mo cost cap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

ALLOWED_VEHICLES = ("SGOV", "BIL")  # Frank's decision: T-bill ETFs only


@dataclass(frozen=True)
class SweepConfig:
    vehicle: str = "SGOV"             # default T-bill ETF
    alt_vehicle: str = "BIL"          # approved alternative
    reserve_pct: float = 0.05         # cash reserve kept for dip deployment...
    reserve_cash: float = 0.0         # ...or this dollar floor, whichever is larger
    min_sweep_amount: float = 500.0   # below this, trading is churn; hold
    max_sweep_weight: float = 0.60    # cap on vehicle value / portfolio value

    def __post_init__(self) -> None:
        if self.vehicle not in ALLOWED_VEHICLES:
            raise ValueError(f"vehicle must be one of {ALLOWED_VEHICLES}")
        if self.alt_vehicle not in ALLOWED_VEHICLES:
            raise ValueError(f"alt_vehicle must be one of {ALLOWED_VEHICLES}")
        if not 0.0 <= self.reserve_pct < 1.0:
            raise ValueError("reserve_pct must be in [0, 1)")
        if self.reserve_cash < 0 or self.min_sweep_amount < 0:
            raise ValueError("reserve_cash and min_sweep_amount must be non-negative")
        if not 0.0 < self.max_sweep_weight <= 1.0:
            raise ValueError("max_sweep_weight must be in (0, 1]")


def _reserve_target(portfolio_value: float, cfg: SweepConfig) -> float:
    return round(max(cfg.reserve_pct * max(portfolio_value, 0.0), cfg.reserve_cash), 2)


def _hold(cfg: SweepConfig, cash: float, portfolio_value: float, reason: str,
          reserve: float, vehicle_value: float) -> Dict[str, Any]:
    return {
        "action": "hold", "vehicle": cfg.vehicle, "shares": 0, "amount": 0.0,
        "reason": reason, "rationale": reason,
        "idle_cash_after": round(cash, 2),
        "idle_pct": round(cash / portfolio_value, 6) if portfolio_value > 0 else 0.0,
        "reserve_target": reserve,
        "vehicle_value_after": round(vehicle_value, 2),
        "vehicle_weight_after": (round(vehicle_value / portfolio_value, 6)
                                 if portfolio_value > 0 else 0.0),
    }


def plan_sweep(cash: float, portfolio_value: float, vehicle_price: Optional[float],
               current_vehicle_shares: int = 0,
               config: Optional[SweepConfig] = None) -> Dict[str, Any]:
    """Plan one sweep step: buy vehicle shares with cash above the dip
    reserve, sell shares to restore a depleted reserve, or hold.

    Whole shares only; cash never goes negative; no trade below
    min_sweep_amount (churn); vehicle value capped at max_sweep_weight
    of the portfolio. An unknown vehicle price is a hold, never a guess.
    """
    cfg = config or SweepConfig()
    cash = max(0.0, float(cash))
    portfolio_value = max(0.0, float(portfolio_value))
    shares_held = max(0, int(current_vehicle_shares or 0))
    reserve = _reserve_target(portfolio_value, cfg)
    if not vehicle_price or float(vehicle_price) <= 0:
        return _hold(cfg, cash, portfolio_value,
                     f"{cfg.vehicle} price unknown/stale; sweep held, no trade on a guessed price",
                     reserve, 0.0)
    price = float(vehicle_price)
    vehicle_value = shares_held * price
    excess = cash - reserve

    if excess >= cfg.min_sweep_amount:
        cap_room = cfg.max_sweep_weight * portfolio_value - vehicle_value
        budget = min(excess, cap_room)
        shares = int(math.floor(budget / price)) if budget > 0 else 0
        amount = round(shares * price, 2)
        if shares <= 0 or amount < cfg.min_sweep_amount:
            return _hold(cfg, cash, portfolio_value,
                         f"sweepable cash ${excess:,.2f} cannot buy "
                         f"${cfg.min_sweep_amount:,.2f} of {cfg.vehicle} within the "
                         f"{cfg.max_sweep_weight:.0%} sweep cap; held as cash",
                         reserve, vehicle_value)
        idle_after = round(cash - amount, 2)
        reason = (f"sweep ${amount:,.2f} idle cash into {shares} share(s) of "
                  f"{cfg.vehicle} (T-bill ETF) at ${price:,.2f}; "
                  f"${idle_after:,.2f} cash reserve kept for dip deployment "
                  f"(target ${reserve:,.2f})")
        return {
            "action": "buy", "vehicle": cfg.vehicle, "shares": shares,
            "amount": amount, "reason": reason, "rationale": reason,
            "idle_cash_after": idle_after,
            "idle_pct": round(idle_after / portfolio_value, 6) if portfolio_value > 0 else 0.0,
            "reserve_target": reserve,
            "vehicle_value_after": round(vehicle_value + amount, 2),
            "vehicle_weight_after": (round((vehicle_value + amount) / portfolio_value, 6)
                                     if portfolio_value > 0 else 0.0),
        }

    shortfall = reserve - cash
    if shortfall >= cfg.min_sweep_amount and shares_held > 0:
        shares = min(shares_held, int(math.ceil(shortfall / price)))
        amount = round(shares * price, 2)
        if amount < cfg.min_sweep_amount:
            return _hold(cfg, cash, portfolio_value,
                         f"reserve shortfall ${shortfall:,.2f} but saleable "
                         f"{cfg.vehicle} is only ${amount:,.2f}, below the "
                         f"${cfg.min_sweep_amount:,.2f} minimum; held",
                         reserve, vehicle_value)
        idle_after = round(cash + amount, 2)
        reason = (f"sell {shares} share(s) of {cfg.vehicle} for ${amount:,.2f} "
                  f"to restore the dip-deployment cash reserve to "
                  f"${idle_after:,.2f} (target ${reserve:,.2f})")
        return {
            "action": "sell", "vehicle": cfg.vehicle, "shares": shares,
            "amount": amount, "reason": reason, "rationale": reason,
            "idle_cash_after": idle_after,
            "idle_pct": round(idle_after / portfolio_value, 6) if portfolio_value > 0 else 0.0,
            "reserve_target": reserve,
            "vehicle_value_after": round(vehicle_value - amount, 2),
            "vehicle_weight_after": (round((vehicle_value - amount) / portfolio_value, 6)
                                     if portfolio_value > 0 else 0.0),
        }

    if excess > 0:
        reason = (f"idle cash ${cash:,.2f} is only ${excess:,.2f} above the "
                  f"${reserve:,.2f} dip reserve, below the "
                  f"${cfg.min_sweep_amount:,.2f} sweep minimum; held as cash (no churn)")
    elif shortfall > 0 and shares_held == 0:
        reason = (f"cash ${cash:,.2f} below the ${reserve:,.2f} dip reserve and no "
                  f"{cfg.vehicle} held to sell; nothing to sweep")
    elif shortfall > 0:
        reason = (f"cash ${cash:,.2f} is ${shortfall:,.2f} below the "
                  f"${reserve:,.2f} dip reserve, inside the "
                  f"${cfg.min_sweep_amount:,.2f} no-churn band; held")
    else:
        reason = (f"cash ${cash:,.2f} sits at the ${reserve:,.2f} dip reserve; "
                  f"nothing idle to sweep into {cfg.vehicle}")
    return _hold(cfg, cash, portfolio_value, reason, reserve, vehicle_value)


def plan_deploy_for_dip(dip_amount: float, cash: float,
                        vehicle_price: Optional[float],
                        current_vehicle_shares: int = 0,
                        config: Optional[SweepConfig] = None) -> Dict[str, Any]:
    """Sell swept shares to fund a dip buy of `dip_amount`.

    Cash on hand is spent first; only the shortfall is raised by selling
    whole vehicle shares (rounding up, so the buy is fully funded when
    shares suffice). The sweep minimum does NOT apply — funding a dip is
    the sweep's purpose, not churn. If shares cannot cover the shortfall,
    all are sold, `funded` is False and the remaining shortfall is
    reported; cash never goes negative and the dip must be resized or
    skipped by the caller, never bought on margin.
    """
    cfg = config or SweepConfig()
    dip_amount = max(0.0, float(dip_amount))
    cash = max(0.0, float(cash))
    shares_held = max(0, int(current_vehicle_shares or 0))
    shortfall = round(max(0.0, dip_amount - cash), 2)

    if shortfall <= 0:
        reason = (f"cash reserve ${cash:,.2f} covers the ${dip_amount:,.2f} dip buy; "
                  f"no {cfg.vehicle} sale needed")
        return {"action": "hold", "vehicle": cfg.vehicle, "shares": 0,
                "amount": 0.0, "proceeds": 0.0, "reason": reason,
                "rationale": reason, "funded": True, "shortfall_remaining": 0.0,
                "cash_available_after_sale": round(cash, 2),
                "idle_cash_after": round(cash - dip_amount, 2)}

    if not vehicle_price or float(vehicle_price) <= 0:
        reason = (f"dip buy needs ${shortfall:,.2f} beyond cash but the "
                  f"{cfg.vehicle} price is unknown/stale; cannot plan the sale")
        return {"action": "hold", "vehicle": cfg.vehicle, "shares": 0,
                "amount": 0.0, "proceeds": 0.0, "reason": reason,
                "rationale": reason, "funded": False,
                "shortfall_remaining": shortfall,
                "cash_available_after_sale": round(cash, 2),
                "idle_cash_after": round(cash, 2)}

    price = float(vehicle_price)
    shares = min(shares_held, int(math.ceil(shortfall / price)))
    proceeds = round(shares * price, 2)
    cash_after_sale = round(cash + proceeds, 2)
    funded = cash_after_sale >= dip_amount
    remaining = round(max(0.0, dip_amount - cash_after_sale), 2)
    if shares == 0:
        reason = (f"dip buy needs ${shortfall:,.2f} beyond cash and no "
                  f"{cfg.vehicle} shares are held; dip cannot be funded from the sweep")
    elif funded:
        reason = (f"sell {shares} share(s) of {cfg.vehicle} for ${proceeds:,.2f} "
                  f"to fund the ${dip_amount:,.2f} dip buy "
                  f"(cash ${cash:,.2f} + proceeds ${proceeds:,.2f})")
    else:
        reason = (f"sell all {shares} share(s) of {cfg.vehicle} for ${proceeds:,.2f}; "
                  f"still ${remaining:,.2f} short of the ${dip_amount:,.2f} dip buy — "
                  f"resize or skip the dip, never buy on margin")
    return {"action": "sell" if shares > 0 else "hold", "vehicle": cfg.vehicle,
            "shares": shares, "amount": proceeds, "proceeds": proceeds,
            "reason": reason, "rationale": reason, "funded": funded,
            "shortfall_remaining": remaining,
            "cash_available_after_sale": cash_after_sale,
            # Cash left after paying for the dip; if unfunded the dip is not
            # paid for, so the raised cash stays idle (never negative).
            "idle_cash_after": round(cash_after_sale - dip_amount, 2) if funded
                               else cash_after_sale}


def sweep_status(cash: float, portfolio_value: float,
                 vehicle_price: Optional[float],
                 current_vehicle_shares: int = 0,
                 config: Optional[SweepConfig] = None) -> Dict[str, Any]:
    """UI read model for idle cash — replaces the Phase 0 placeholder
    'residue from caps/rounding/vetoed buys; T-bill sweep is Phase 1'."""
    cfg = config or SweepConfig()
    cash = max(0.0, float(cash))
    portfolio_value = max(0.0, float(portfolio_value))
    shares = max(0, int(current_vehicle_shares or 0))
    reserve = _reserve_target(portfolio_value, cfg)
    sweepable = round(max(0.0, cash - reserve), 2)
    value = round(shares * float(vehicle_price), 2) if vehicle_price else 0.0

    if shares > 0 and vehicle_price:
        reason = (f"idle cash swept to {cfg.vehicle} (T-bill ETF): "
                  f"{shares} share(s) worth ${value:,.2f}; ${cash:,.2f} cash "
                  f"reserve kept for dip deployment (target ${reserve:,.2f})")
    elif shares > 0:
        reason = (f"{shares} share(s) of {cfg.vehicle} (T-bill ETF) held, price "
                  f"unknown/stale; ${cash:,.2f} cash reserve kept for dip deployment")
    elif sweepable >= cfg.min_sweep_amount:
        reason = (f"${sweepable:,.2f} idle cash above the ${reserve:,.2f} dip "
                  f"reserve is ready to sweep into {cfg.vehicle} (T-bill ETF) "
                  f"on the next run")
    else:
        reason = (f"cash ${cash:,.2f} held as the dip-deployment reserve "
                  f"(target ${reserve:,.2f}); nothing above the "
                  f"${cfg.min_sweep_amount:,.2f} minimum to sweep into "
                  f"{cfg.vehicle} (T-bill ETF)")
    return {
        "vehicle": cfg.vehicle,
        "alt_vehicle": cfg.alt_vehicle,
        "shares": shares,
        "value": value,
        "vehicle_weight": round(value / portfolio_value, 6) if portfolio_value > 0 else 0.0,
        "idle_cash": round(cash, 2),
        "idle_pct": round(cash / portfolio_value, 6) if portfolio_value > 0 else 0.0,
        "reserve_target": reserve,
        "sweepable_cash": sweepable,
        "reason": reason,
    }
