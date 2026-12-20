"""
test_phase1_dip_sweep.py — offline asserts for dip_scanner + cash_sweep.

Standalone (no pytest, no network):  .venv/bin/python test_phase1_dip_sweep.py
"""

from datetime import date, timedelta

import cash_sweep as cs
import dip_scanner as ds

TODAY = date(2026, 12, 21)
DOWN = {"spy_day_change": -0.02, "as_of": "2026-12-21T15:45:00-05:00"}


def article(headline, source="Reuters"):
    return {"headline": headline, "url": f"https://example.test/{source}",
            "source": source, "published_at": "2026-12-21T14:00:00+00:00",
            "summary": "", "symbols": ["AAA"], "fetched_at": "2026-12-21T15:00:00+00:00"}


MARKET_NEWS = [article("Stocks slide as broad selloff hits Wall Street")]


def candidate(**over):
    base = {"symbol": "AAA", "price": 96.0, "prev_close": 100.0,
            "day_change": -0.04, "daily_vol": 0.015, "quality_pct": 0.90,
            "momentum_12_1": 0.25, "articles": list(MARKET_NEWS),
            "thesis_breaking": False, "current_weight": 0.0, "volume_ratio": 1.0}
    base.update(over)
    return base


def one(cands, market=DOWN, config=None, recently=None, **kw):
    out = ds.scan(cands, market, config, recently, today=TODAY, **kw)
    assert len(out) == 1, out
    return out[0]


# ---------------------------------------------------------------------------
# Dip scanner: market gate, trigger, quality, trend
# ---------------------------------------------------------------------------
def test_market_up_no_buys():
    d = one([candidate()], market={"spy_day_change": 0.005})
    assert d["action"] == "dip_pass" and d["proposed_weight"] == 0.0, d
    assert "not a broad selloff" in d["reason"]
    # Market barely down is also not a broad selloff.
    assert one([candidate()], market={"spy_day_change": -0.005})["action"] == "dip_pass"
    # Unknown market: never buy blind.
    assert one([candidate()], market={})["action"] == "dip_pass"


def test_no_trigger_no_decision():
    assert ds.scan([candidate(day_change=-0.01, daily_vol=0.02)], DOWN,
                   today=TODAY) == []
    # % trigger met but not sigmas (wild stock): 'both' mode stands down.
    assert ds.scan([candidate(day_change=-0.04, daily_vol=0.04)], DOWN,
                   today=TODAY) == []
    # ...and 'either' mode takes it.
    cfg = ds.DipConfig(trigger_mode="either")
    assert one([candidate(day_change=-0.04, daily_vol=0.04)], config=cfg)["action"] == "dip_buy"


def test_happy_path_buy_and_journal():
    d = one([candidate()], model="gemini-4-neon", tier="high")
    assert d["action"] == "dip_buy", d
    assert 0 < d["proposed_weight"] <= 0.08
    assert d["resulting_weight"] == d["proposed_weight"]
    assert d["trigger"]["drop_pct"] == 0.04
    assert abs(d["trigger"]["drop_sigmas"] - 0.04 / 0.015) < 1e-3
    j = d["journal"]
    assert j["action"] == "dip_buy" and j["symbol"] == "AAA"
    assert j["citations"][0]["source"] == "Reuters"
    assert "broad selloff" in j["citations"][0]["headline"]
    assert j["predicted_outcome"] and j["horizon_days"] == 20
    assert 0.3 <= j["confidence"] <= 0.85
    assert "inverse-vol" in j["sizing_rationale"]
    assert j["rejected_alternatives"]
    assert j["model"] == "gemini-4-neon" and j["tier"] == "high"
    assert d["model"] == "gemini-4-neon" and d["tier"] == "high"


def test_quality_gate():
    d = one([candidate(quality_pct=0.50)])
    assert d["action"] == "dip_pass" and "quality" in d["reason"]
    assert d["journal"]["citations"], "passes are journaled with citations"
    assert one([candidate(quality_pct=None)])["action"] == "dip_pass"
    # Percent-form quality (90 rather than 0.90) is normalised, not misread.
    assert one([candidate(quality_pct=90)])["action"] == "dip_buy"


def test_trend_must_be_intact():
    assert one([candidate(momentum_12_1=-0.10)])["action"] == "dip_pass"
    assert one([candidate(momentum_12_1=0.0)])["action"] == "dip_pass"
    assert one([candidate(momentum_12_1=None)])["action"] == "dip_pass"


# ---------------------------------------------------------------------------
# Dip scanner: thesis veto + corroboration
# ---------------------------------------------------------------------------
def test_thesis_breaking_veto():
    arts = [article("AAA restates earnings amid fraud probe", "Reuters"),
            article("AAA shares halted after accounting investigation", "Bloomberg")]
    d = one([candidate(articles=arts, thesis_breaking=True)])
    assert d["action"] == "dip_veto" and d["proposed_weight"] == 0.0
    assert len(d["journal"]["citations"]) == 2
    assert d["journal"]["action"] == "dip_veto"
    # Veto holds even when the market is up: never buy a broken thesis.
    assert one([candidate(articles=arts, thesis_breaking=True)],
               market={"spy_day_change": 0.01})["action"] == "dip_veto"


def test_uncorroborated_alarm_passes():
    # Single source, move under the 3% price-corroboration bar, quiet volume:
    # hold pending corroboration — neither buy nor veto.
    cfg = ds.DipConfig(trigger_mode="either")
    d = one([candidate(day_change=-0.025, daily_vol=0.01, thesis_breaking=None,
                       articles=[article("AAA faces SEC investigation", "Reuters")])],
            config=cfg)
    assert d["action"] == "dip_pass", d
    assert "without corroboration" in d["reason"]
    assert d["corroboration"]["corroborated"] is False
    assert d["journal"]["citations"][0]["source"] == "Reuters"


def test_corroborated_thesis_signal_vetoes_without_model_read():
    arts = [article("AAA faces SEC investigation", "Reuters"),
            article("Regulators probe AAA accounting", "Bloomberg")]
    d = one([candidate(articles=arts, thesis_breaking=None)])
    assert d["action"] == "dip_veto", d
    assert d["corroboration"]["corroborated"] is True
    # An explicit clean thesis read overrides crude keyword matching.
    clean = one([candidate(articles=[article("AAA wins lawsuit appeal", "Reuters"),
                                     article("Court clears AAA", "Bloomberg")],
                           thesis_breaking=False)])
    assert clean["action"] == "dip_buy", clean


def test_idiosyncratic_crash_passes():
    d = one([candidate(day_change=-0.15, daily_vol=0.02, articles=[])])
    assert d["action"] == "dip_pass" and "idiosyncratic" in d["reason"]


def test_classify_drop():
    m = ds.classify_drop(MARKET_NEWS, -0.04, -0.02)
    assert m["classification"] == "market_driven" and not m["alarming"]
    i = ds.classify_drop([], -0.09, -0.02)
    assert i["classification"] == "idiosyncratic" and i["excess_drop"] == -0.07
    t = ds.classify_drop([article("AAA files for bankruptcy", "Reuters")], -0.04, -0.02)
    assert t["classification"] == "thesis_breaking" and t["thesis_breaking_signals"]
    u = ds.classify_drop([], -0.01, 0.005)
    assert u["classification"] == "unclear"


# ---------------------------------------------------------------------------
# Dip scanner: sizing, approval, cooldown, per-run cap
# ---------------------------------------------------------------------------
def test_sizing_caps_and_scaling():
    # Huge drop, calm stock: raw size exceeds the cap, proposed == cap.
    d = one([candidate(day_change=-0.09, daily_vol=0.008)])
    assert d["action"] == "dip_buy" and d["proposed_weight"] == 0.08, d
    # Deeper drop sizes larger; wilder stock sizes smaller.
    shallow = one([candidate(day_change=-0.03, daily_vol=0.012)])
    deep = one([candidate(day_change=-0.06, daily_vol=0.012)])
    assert deep["proposed_weight"] > shallow["proposed_weight"]
    calm = one([candidate(day_change=-0.06, daily_vol=0.01)])
    wild = one([candidate(day_change=-0.06, daily_vol=0.03)])
    assert calm["proposed_weight"] > wild["proposed_weight"]
    # Room to the position cap binds when already holding most of it.
    room = one([candidate(current_weight=0.07)])
    assert room["proposed_weight"] <= 0.01 + 1e-9
    assert one([candidate(current_weight=0.08)])["action"] == "dip_pass"


def test_over_10pct_needs_approval():
    cfg = ds.DipConfig(base_weight=0.09, max_position_weight=0.15)
    d = one([candidate(day_change=-0.06, daily_vol=0.01)], config=cfg)
    assert d["action"] == "awaiting_approval", d
    assert d["proposed_weight"] == 0.15 > 0.10
    assert "approval" in d["reason"]
    assert d["journal"]["action"] == "awaiting_approval"
    # Same name under default caps is an autonomous buy, not approval-gated.
    assert one([candidate(day_change=-0.06, daily_vol=0.01)])["action"] == "dip_buy"


def test_cooldown():
    recent = {"AAA": TODAY - timedelta(days=2)}
    d = one([candidate()], recently=recent)
    assert d["action"] == "dip_pass" and "cooldown" in d["reason"]
    old = {"AAA": (TODAY - timedelta(days=10)).isoformat()}
    assert one([candidate()], recently=old)["action"] == "dip_buy"
    assert one([candidate()], recently={"AAA": 5})["action"] == "dip_buy"  # boundary
    assert one([candidate()], recently={"AAA"})["action"] == "dip_pass"    # set form
    assert one([candidate()], recently={"BBB": TODAY})["action"] == "dip_buy"


def test_max_buys_per_run_ranked_by_quality():
    cfg = ds.DipConfig(max_dip_buys_per_run=2)
    cands = [candidate(symbol="LOW", quality_pct=0.75),
             candidate(symbol="TOP", quality_pct=0.99),
             candidate(symbol="MID", quality_pct=0.85)]
    out = ds.scan(cands, DOWN, cfg, today=TODAY)
    by_symbol = {d["symbol"]: d for d in out}
    assert by_symbol["TOP"]["action"] == "dip_buy"
    assert by_symbol["MID"]["action"] == "dip_buy"
    assert by_symbol["LOW"]["action"] == "dip_pass"
    assert "per-run cap" in by_symbol["LOW"]["reason"]
    assert by_symbol["LOW"]["journal"]["action"] == "dip_pass"
    assert [d["symbol"] for d in out] == ["LOW", "TOP", "MID"]  # input order kept


def test_every_trigger_journaled():
    cands = [candidate(symbol="BUY"),
             candidate(symbol="PASS", quality_pct=0.4),
             candidate(symbol="VETO", thesis_breaking=True,
                       articles=[article("VETO cuts guidance", "Reuters")])]
    out = ds.scan(cands, DOWN, today=TODAY, model="m", tier="fast")
    assert [d["action"] for d in out] == ["dip_buy", "dip_pass", "dip_veto"]
    for d in out:
        j = d["journal"]
        assert j["citations"] and j["predicted_outcome"] and j["horizon_days"]
        assert j["confidence"] is not None and j["sizing_rationale"]
        assert j["rejected_alternatives"] and j["model"] == "m" and j["tier"] == "fast"


# ---------------------------------------------------------------------------
# Cash sweep
# ---------------------------------------------------------------------------
def test_sweep_buy_keeps_reserve():
    p = cs.plan_sweep(cash=20_000, portfolio_value=100_000, vehicle_price=100.0)
    assert p["action"] == "buy" and p["vehicle"] == "SGOV"
    assert p["shares"] == 150 and p["amount"] == 15_000.0
    assert p["idle_cash_after"] == 5_000.0 and p["idle_pct"] == 0.05
    assert p["reserve_target"] == 5_000.0
    assert "SGOV" in p["reason"] and "reserve" in p["reason"]


def test_sweep_reserve_floor_and_whole_shares():
    cfg = cs.SweepConfig(reserve_cash=8_000)
    p = cs.plan_sweep(20_000, 100_000, 100.0, config=cfg)
    assert p["reserve_target"] == 8_000.0 and p["shares"] == 120
    assert p["idle_cash_after"] == 8_000.0
    # Whole shares: $15,050 excess at $100.30 buys 150 shares, never 150.05.
    p = cs.plan_sweep(20_050, 100_000, 100.30)
    assert p["shares"] == 150 and p["amount"] == 15_045.0
    assert p["idle_cash_after"] >= p["reserve_target"]


def test_sweep_min_amount_no_churn():
    p = cs.plan_sweep(cash=5_400, portfolio_value=100_000, vehicle_price=100.0)
    assert p["action"] == "hold" and p["shares"] == 0 and p["amount"] == 0.0
    assert p["idle_cash_after"] == 5_400.0
    assert "minimum" in p["reason"]


def test_sweep_max_weight_cap():
    p = cs.plan_sweep(cash=90_000, portfolio_value=100_000, vehicle_price=100.0)
    assert p["action"] == "buy" and p["shares"] == 600 and p["amount"] == 60_000.0
    assert p["vehicle_weight_after"] == 0.60 and p["idle_cash_after"] == 30_000.0
    # Already at the cap: nothing more sweeps.
    p = cs.plan_sweep(20_000, 100_000, 100.0, current_vehicle_shares=600)
    assert p["action"] == "hold"


def test_sweep_sell_restores_reserve():
    p = cs.plan_sweep(cash=1_000, portfolio_value=100_000, vehicle_price=100.0,
                      current_vehicle_shares=100)
    assert p["action"] == "sell" and p["shares"] == 40 and p["amount"] == 4_000.0
    assert p["idle_cash_after"] == 5_000.0
    # Small shortfall inside the no-churn band: hold.
    p = cs.plan_sweep(4_800, 100_000, 100.0, current_vehicle_shares=100)
    assert p["action"] == "hold"
    # Unknown price: hold, never guess.
    assert cs.plan_sweep(20_000, 100_000, None)["action"] == "hold"


def test_deploy_for_dip():
    # Cash covers it: no sale.
    p = cs.plan_deploy_for_dip(3_000, cash=5_000, vehicle_price=100.0,
                               current_vehicle_shares=100)
    assert p["action"] == "hold" and p["shares"] == 0 and p["funded"]
    assert p["idle_cash_after"] == 2_000.0
    # Shortfall raised by selling whole shares, rounding up.
    p = cs.plan_deploy_for_dip(12_050, cash=5_000, vehicle_price=100.0,
                               current_vehicle_shares=100)
    assert p["action"] == "sell" and p["shares"] == 71 and p["proceeds"] == 7_100.0
    assert p["funded"] and p["shortfall_remaining"] == 0.0
    assert p["idle_cash_after"] == 50.0
    # Sweep minimum does not block funding a dip.
    p = cs.plan_deploy_for_dip(5_200, cash=5_000, vehicle_price=100.0,
                               current_vehicle_shares=100)
    assert p["action"] == "sell" and p["shares"] == 2 and p["funded"]
    # Insufficient shares: sell all, report shortfall, cash never negative.
    p = cs.plan_deploy_for_dip(20_000, cash=1_000, vehicle_price=100.0,
                               current_vehicle_shares=50)
    assert p["action"] == "sell" and p["shares"] == 50 and not p["funded"]
    assert p["shortfall_remaining"] == 14_000.0
    assert p["idle_cash_after"] == 6_000.0 >= 0
    # Nothing held: cannot fund.
    p = cs.plan_deploy_for_dip(9_000, cash=1_000, vehicle_price=100.0,
                               current_vehicle_shares=0)
    assert p["action"] == "hold" and not p["funded"]
    assert p["shortfall_remaining"] == 8_000.0


def test_sweep_status():
    s = cs.sweep_status(cash=5_000, portfolio_value=100_000, vehicle_price=100.0,
                        current_vehicle_shares=150)
    assert s["vehicle"] == "SGOV" and s["shares"] == 150 and s["value"] == 15_000.0
    assert s["idle_cash"] == 5_000.0 and s["idle_pct"] == 0.05
    assert s["vehicle_weight"] == 0.15 and s["sweepable_cash"] == 0.0
    assert "SGOV" in s["reason"] and "Phase 1" not in s["reason"]
    s = cs.sweep_status(20_000, 100_000, 100.0, current_vehicle_shares=0)
    assert s["sweepable_cash"] == 15_000.0 and "ready to sweep" in s["reason"]
    s = cs.sweep_status(5_000, 100_000, 100.0, current_vehicle_shares=0)
    assert "reserve" in s["reason"]
    # BIL is the approved alternative vehicle.
    s = cs.sweep_status(5_000, 100_000, 90.0, 10, cs.SweepConfig(vehicle="BIL"))
    assert s["vehicle"] == "BIL" and s["value"] == 900.0


def test_config_validation():
    for make in (lambda: ds.DipConfig(trigger_mode="sometimes"),
                 lambda: ds.DipConfig(min_quality_pct=1.5),
                 lambda: cs.SweepConfig(vehicle="SPY"),
                 lambda: cs.SweepConfig(reserve_pct=1.0)):
        try:
            make()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid config accepted")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"ok {name}")
    print(f"\n{len(tests)} tests passed")
