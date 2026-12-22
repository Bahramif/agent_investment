"""
test_learning.py — Phase 1 learning-loop acceptance tests.
Offline fakes only: synthetic price histories, fake LLM, no network.
Run: .venv/bin/python test_learning.py
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import learning
from evidence import journal_entry
from learning import (MISTAKE_TAXONOMY, calibration, classify_mistake,
                      enrich_entry, grade_entry, grade_journal,
                      propose_parameter_change, retrieve_memories,
                      rollback_record, shadow_evaluate, weekly_post_mortem)

START = date(2026, 1, 5)  # a Monday
AT = datetime(2026, 1, 5, 20, 45, tzinfo=timezone.utc)
CITE = {"headline": "AAA beats earnings", "url": "https://example.com/a",
        "source": "Reuters", "published_at": "2026-01-05T15:00:00+00:00"}
CITE2 = {**CITE, "headline": "AAA raises guidance", "source": "Bloomberg",
         "url": "https://example.com/b"}


def ok(msg):
    print(f"✓ {msg}")


def hist(prices, start=START):
    return [((start + timedelta(days=i)).isoformat(), float(p))
            for i, p in enumerate(prices)]


def flat(price, n=70):
    return hist([price] * n)


def jump(entry_price, later_price, n=70):
    """Entry bar at entry_price, every later bar at later_price."""
    return hist([entry_price] + [later_price] * (n - 1))


def make(action="buy", symbol="AAA", confidence=0.8, citations=(CITE, CITE2),
         thesis="AAA thesis", **kw):
    entry = journal_entry(action=action, symbol=symbol, thesis=thesis,
                          citations=list(citations), confidence=confidence,
                          predicted_outcome="outperform", horizon_days=20,
                          source="claude", model="gemini-4-neon", tier="high",
                          at=AT, **kw)
    return enrich_entry(entry, entry_price=100.0,
                        benchmark_prices={"SPY": 500.0, "equal_weight": 100.0},
                        portfolio_id="p1")


def graded(confidence, outcome, *, action="buy", symbol="AAA", model="m1",
           tier="high", signed=0.03, at="2026-01-06T20:45:00+00:00",
           mistake=None, thesis="t", brier=None, weight=None):
    """Hand-built graded entry with explicit Brier, for known-value math."""
    if brier is None:
        y = 1.0 if outcome == "correct" else 0.0 if outcome == "incorrect" else 0.5
        brier = (confidence - y) ** 2 if confidence is not None else None
    return {
        "id": f"dec_{symbol}_{action}_{confidence}_{outcome}_{at}",
        "at": at, "action": action, "symbol": symbol, "thesis": thesis,
        "citations": [CITE, CITE2], "scores": {"weight": weight},
        "confidence": confidence, "horizon_days": 20, "source": "claude",
        "model": model, "tier": tier,
        "grades": {"20": {"horizon_days": 20, "outcome": outcome,
                          "correct": {"correct": True, "incorrect": False}.get(outcome),
                          "signed_excess": signed, "excess": signed,
                          "primary_benchmark": "SPY", "brier": brier,
                          "mistake_class": mistake}},
    }


# --- Enrichment: stable id, direction, no mutation --------------------------
raw = journal_entry(action="buy", symbol="AAA", thesis="t", citations=[CITE],
                    confidence=0.8, at=AT, source="claude")
e1 = enrich_entry(raw, entry_price=100.0, benchmark_prices={"spy": 500.0},
                  portfolio_id="p1")
e2 = enrich_entry(raw, entry_price=101.0, benchmark_prices={"SPY": 505.0},
                  portfolio_id="p1")
assert e1["id"] == e2["id"] and e1["id"].startswith("dec_"), (e1["id"], e2["id"])
assert "id" not in raw, "input must not be mutated"
assert e1["benchmarks"] == {"SPY": 500.0} and e1["grades"] == {}
assert e1["entry_date"] == "2026-01-05" and e1["portfolio_id"] == "p1"
named = enrich_entry(raw, portfolio_id="p1", portfolio_name="Tech")
assert named["portfolio_name"] == "Tech" and named["id"] == e1["id"], \
    "portfolio_name is a display label, not part of decision identity"
other = enrich_entry({**raw, "thesis": "different"}, portfolio_id="p1")
assert other["id"] != e1["id"]
for action, direction, sign in [
        ("buy", "long", 1), ("dip_buy", "long", 1),
        ("sell", "avoid", -1), ("exit", "avoid", -1), ("veto", "avoid", -1),
        ("dip_pass", "avoid", -1), ("awaiting_approval", "avoid", -1),
        ("hold", "hold", 1), ("hold_pending_corroboration", "hold", 1),
        ("recalibrate", "neutral", 0)]:
    got = enrich_entry({**raw, "action": action})
    assert (got["direction"], got["direction_sign"]) == (direction, sign), action
try:
    enrich_entry(raw, entry_price=0)
    raise AssertionError("non-positive entry price must raise")
except ValueError:
    pass
ok("enrichment: stable hash id (price-independent), direction per action, input untouched")

# --- Grading: buy/sell/hold/veto and friends at all horizons ----------------
spy, ew = flat(500.0), flat(100.0)
buy = grade_entry(make("buy"), jump(100, 110), {"SPY": spy}, ew, today="2026-12-31")
assert set(buy["grades"]) == {"1", "5", "20", "60"}, buy["grades"].keys()
g = buy["grades"]["20"]
assert abs(g["symbol_return"] - 0.10) < 1e-9 and abs(g["excess_vs_spy"] - 0.10) < 1e-9
assert g["outcome"] == "correct" and g["correct"] is True
assert abs(g["brier"] - 0.04) < 1e-9, g["brier"]  # (0.8 - 1)^2
assert g["mistake_class"] is None and g["primary_benchmark"] == "SPY"

sell = grade_entry(make("sell"), jump(100, 90), {"SPY": spy}, ew)
g = sell["grades"]["5"]
assert g["outcome"] == "correct" and abs(g["signed_excess"] - 0.10) < 1e-9
assert abs(g["avoided_loss"] - 0.10) < 1e-9 and g["missed_gain"] == 0.0

hold = grade_entry(make("hold"), jump(100, 90), {"SPY": spy}, ew)
assert hold["grades"]["20"]["outcome"] == "incorrect", "holding through a fall is graded"
assert hold["grades"]["20"]["signed_excess"] < 0

veto = grade_entry(make("veto"), jump(100, 110), {"SPY": spy}, ew)
g = veto["grades"]["20"]
assert g["outcome"] == "incorrect" and abs(g["missed_gain"] - 0.10) < 1e-9
assert g["avoided_loss"] == 0.0

pending = grade_entry(make("hold_pending_corroboration"), jump(100, 110),
                      {"SPY": spy}, ew)
assert pending["grades"]["20"]["outcome"] == "correct"
awaiting = grade_entry(make("awaiting_approval"), jump(100, 90), {"SPY": spy}, ew)
assert awaiting["grades"]["20"]["outcome"] == "correct", "proposed sell graded as avoid"
assert grade_entry(make("dip_buy"), jump(100, 110), {"SPY": spy}, ew)["grades"]["1"]["outcome"] == "correct"
assert grade_entry(make("dip_pass"), jump(100, 90), {"SPY": spy}, ew)["grades"]["1"]["outcome"] == "correct"
ok("grading: buy/sell/hold/veto/dip/pending/awaiting graded at 1/5/20/60d, avoided loss & missed gain booked")

# --- Grading: benchmark excess, neutral band, missing confidence ------------
rising_spy = jump(500, 525)     # SPY +5%
rising_ew = jump(100, 102)      # equal-weight +2%
g = grade_entry(make("buy"), jump(100, 110), {"SPY": rising_spy},
                rising_ew)["grades"]["1"]
assert abs(g["spy_return"] - 0.05) < 1e-9 and abs(g["equal_weight_return"] - 0.02) < 1e-9
assert abs(g["excess_vs_spy"] - 0.05) < 1e-9 and abs(g["excess_vs_equal_weight"] - 0.08) < 1e-9
# Rising but lagging SPY is incorrect: capital had a better home.
lag = grade_entry(make("buy"), jump(100, 103), {"SPY": rising_spy}, ew)["grades"]["1"]
assert lag["symbol_return"] > 0 and lag["outcome"] == "incorrect"
neutral = grade_entry(make("buy"), jump(100, 100.3), {"SPY": spy}, ew)["grades"]["1"]
assert neutral["outcome"] == "neutral" and neutral["correct"] is None
assert abs(neutral["brier"] - 0.09) < 1e-9  # (0.8 - 0.5)^2
no_conf = grade_entry(make("buy", confidence=None), jump(100, 110),
                      {"SPY": spy}, ew)["grades"]["1"]
assert no_conf["outcome"] == "correct" and no_conf["brier"] is None
unknown = grade_entry(make("recalibrate"), jump(100, 110), {"SPY": spy}, ew)
assert unknown["grades"]["1"]["outcome"] == "neutral"
ok("grading: excess vs SPY and equal-weight, neutral band, Brier incl. neutral/missing confidence")

# --- Grading: insufficient bars / today cutoff / no history -----------------
short = grade_entry(make("buy"), hist([100, 101, 102]), {"SPY": spy}, ew)
assert set(short["grades"]) == {"1"}, short["grades"].keys()
assert grade_entry(make("buy"), hist([100]), {"SPY": spy}, ew)["grades"] == {}
assert grade_entry(make("buy"), None, {"SPY": spy}, ew)["grades"] == {}
cutoff = grade_entry(make("buy"), jump(100, 110), {"SPY": spy}, ew,
                     today=START + timedelta(days=2))
assert set(cutoff["grades"]) == {"1"}, "future bars must not grade early"
ok("grading: insufficient bars or future-dated bars produce no grade, never an extrapolation")

# --- grade_journal ------------------------------------------------------------
entries = [make("buy", symbol="AAA"), make("sell", symbol="BBB"),
           make("buy", symbol="ZZZ")]
updated, summary = grade_journal(
    entries, {"AAA": jump(100, 110), "BBB": jump(100, 90)},
    {"SPY": spy}, ew, today="2026-12-31")
assert summary["n_entries"] == 3 and summary["n_graded"] == 2
assert summary["n_ungraded"] == 1, "no-history entry counted, not dropped"
assert summary["by_horizon"]["20"]["correct"] == 2
assert summary["calibration"]["n_graded"] == 2
assert updated[2]["grades"] == {}
ok("grade_journal: updated entries + summary, ungraded counted honestly")

# --- Calibration / Brier on known values --------------------------------------
cal_entries = [
    graded(0.95, "correct", model="m1", tier="high", action="buy", brier=0.0025),
    graded(0.85, "incorrect", model="m1", tier="high", action="sell",
           signed=-0.04, brier=0.7225),
    graded(0.55, "correct", model="m2", tier="medium", action="buy", brier=0.2025),
    graded(0.45, "incorrect", model="m2", tier="medium", action="hold",
           signed=-0.02, brier=0.2025),
]
cal = calibration(cal_entries)
assert cal["n_graded"] == 4 and cal["accuracy"] == 0.5
assert abs(cal["brier"] - 0.2825) < 1e-9, cal["brier"]  # mean of the four above
bins = {b["label"]: b for b in cal["bins"]}
assert [b["label"] for b in cal["bins"]] == ["0.0-0.5", "0.5-0.6", "0.6-0.7",
                                             "0.7-0.8", "0.8-0.9", "0.9-1.0"]
assert bins["0.0-0.5"]["n"] == 1 and bins["0.0-0.5"]["accuracy"] == 0.0
assert bins["0.5-0.6"]["accuracy"] == 1.0 and bins["0.9-1.0"]["n"] == 1
assert bins["0.6-0.7"]["n"] == 0 and bins["0.6-0.7"]["accuracy"] is None
assert cal["by_model"]["m1"]["n"] == 2 and cal["by_model"]["m1"]["accuracy"] == 0.5
assert cal["by_tier"]["medium"]["n"] == 2 and cal["by_action"]["hold"]["n"] == 1
edge = calibration([graded(1.0, "correct", brier=0.0)])
assert {b["label"]: b for b in edge["bins"]}["0.9-1.0"]["n"] == 1, "1.0 in top bin"
assert calibration([])["brier"] is None and calibration([])["n_graded"] == 0
ok("calibration: reliability bins, Brier math, by model/tier/action breakdowns")

# --- Duplicate predictions: one shared verdict, two portfolios ---------------
# Dec 22, 2026 live: AMAT held in both checked portfolios journaled two
# identical hold predictions (same shared NewsBook verdict). Both records
# stay; aggregate statistics count the prediction once.
amat_a = {**graded(0.85, "incorrect", symbol="AMAT", action="hold",
                   signed=-0.04, brier=0.7225),
          "portfolio_id": "p1", "portfolio_name": "Oct 30- AI+Industry",
          "thesis": "portfolio A reason string", "predicted_outcome": "hold vs SPY"}
amat_b = {**amat_a, "id": "dec_amat_other_portfolio", "portfolio_id": "p2",
          "portfolio_name": "Other", "thesis": "portfolio B reason string"}
other = graded(0.95, "correct", symbol="CSX", action="hold", brier=0.0025)
dup_cal = calibration([amat_a, amat_b, other])
assert dup_cal["n_entries"] == 3 and dup_cal["n_graded"] == 2, dup_cal
assert dup_cal["n_duplicates_collapsed"] == 1, dup_cal
assert abs(dup_cal["brier"] - (0.7225 + 0.0025) / 2) < 1e-9, dup_cal["brier"]
# A re-judged verdict (different confidence) is a different prediction.
rejudged = {**amat_b, "id": "dec_amat_rejudged", "confidence": 0.7,
            "grades": {"20": {**amat_b["grades"]["20"], "brier": 0.49}}}
assert calibration([amat_a, rejudged])["n_graded"] == 2
# The min-samples gate and memory retrieval dedupe the same way.
few_dup = [graded(0.8, "correct", at=f"2026-01-{6 + i:02d}T20:45:00+00:00")
           for i in range(5)]
few_dup.append({**few_dup[0], "id": "dec_dup", "portfolio_id": "p2"})
assert propose_parameter_change("min_confidence", 0.5, 0.7,
                                few_dup)["n_graded"] == 5
mem_dup = [graded(0.8, "correct", symbol="AAA", action="buy"),
           {**graded(0.8, "correct", symbol="AAA", action="buy"),
            "id": "dec_mem_dup", "portfolio_id": "p2"}]
assert len(retrieve_memories(mem_dup, symbol="AAA", k=2)) == 1
ok("duplicate predictions: cross-portfolio records kept, counted once in aggregates")

# --- Mistake taxonomy -----------------------------------------------------------
assert len(MISTAKE_TAXONOMY) == 9 and all(MISTAKE_TAXONOMY.values())


def mistake_case(action="buy", citations=(CITE, CITE2), confidence=0.8,
                 scores=None, source="claude", **grade_kw):
    entry = {"action": action, "symbol": "AAA", "at": AT.isoformat(),
             "citations": list(citations), "confidence": confidence,
             "scores": scores or {"weight": 0.05}, "source": source,
             "grades": grade_kw.pop("grades", {})}
    grade = {"horizon_days": 20, "outcome": "incorrect", "excess": -0.03,
             "excess_vs_spy": -0.03, "excess_vs_equal_weight": None,
             "spy_return": 0.0, "symbol_return": -0.03}
    grade.update(grade_kw)
    return classify_mistake(entry, grade)


assert mistake_case(excess=-0.12, excess_vs_spy=-0.12, symbol_return=-0.11,
                    spy_return=0.01, citations=(CITE, CITE2, CITE)) == "thesis_wrong"
assert mistake_case(horizon_days=5, grades={"20": {"horizon_days": 20,
                    "outcome": "correct"}}) == "timing"
assert mistake_case(scores={"weight": 0.25}, excess=-0.04,
                    excess_vs_spy=-0.04) == "sizing"
assert mistake_case(scores={"weight": 0.05, "data_age_days": 10}) == "stale_data"
assert mistake_case(citations=(CITE,), confidence=0.9) == "single_source"
assert mistake_case(action="sell", excess=0.08, excess_vs_spy=0.08,
                    symbol_return=0.08) == "overreaction_news"
assert mistake_case(action="hold", excess=-0.08, excess_vs_spy=-0.08,
                    symbol_return=-0.08) == "underreaction_news"
assert mistake_case(excess=-0.01, excess_vs_spy=-0.01, spy_return=-0.10,
                    symbol_return=-0.11) == "regime_misread"
assert mistake_case(excess=-0.02, excess_vs_spy=-0.02,
                    excess_vs_equal_weight=0.03) == "benchmark_drift"
assert classify_mistake({"action": "buy"}, {"outcome": "correct"}) is None
assert classify_mistake({"action": "buy"}, {"outcome": "neutral"}) is None
# ...and grading attaches the class itself:
over = grade_entry(make("sell"), jump(100, 108), {"SPY": spy}, ew)
assert over["grades"]["20"]["mistake_class"] == "overreaction_news"
ok("taxonomy: 9 classes, every rule fires on its case, correct/neutral are not mistakes")

# --- Weekly post-mortem ---------------------------------------------------------
week_entries = [
    graded(0.9, "incorrect", symbol="AAA", action="sell", signed=-0.08,
           mistake="overreaction_news", at="2026-01-06T20:45:00+00:00"),
    graded(0.8, "correct", symbol="BBB", action="buy", signed=0.06,
           at="2026-01-07T20:45:00+00:00"),
    graded(0.7, "incorrect", symbol="CCC", action="buy", signed=-0.03,
           mistake="thesis_wrong", at="2026-01-08T20:45:00+00:00"),
    graded(0.9, "correct", symbol="DDD", action="buy", signed=0.20,
           at="2026-01-20T20:45:00+00:00"),          # outside the week
    {**graded(0.9, "correct", symbol="EEE"), "grades": {}},  # ungraded
]
pm = weekly_post_mortem(week_entries, "2026-01-05")
assert pm["week"] == "2026-01-05" and pm["n_decisions"] == 4 and pm["n_graded"] == 3
assert pm["mistakes"] == {"overreaction_news": 1, "thesis_wrong": 1}
assert pm["worst"][0]["symbol"] == "AAA" and pm["best"][0]["symbol"] == "BBB"
assert pm["narrative_source"] == "template" and "3 graded" in pm["narrative"]
assert pm["tier"] == "high"
import llm
assert pm["model"] == llm.resolved_model_for_task("post_mortem")

captured = {}


def fake_llm(prompt):
    captured["prompt"] = prompt
    return "Fake narrative using only the supplied numbers."


pm_llm = weekly_post_mortem(week_entries, START, llm_call=fake_llm)
assert pm_llm["narrative_source"] == "llm"
assert pm_llm["narrative"].startswith("Fake narrative")
assert "ONLY numbers" in captured["prompt"] and '"n_graded": 3' in captured["prompt"]
assert "tier=high" in captured["prompt"] and pm_llm["model"] in captured["prompt"]


def broken_llm(prompt):
    raise RuntimeError("model unavailable")


pm_fb = weekly_post_mortem(week_entries, START, llm_call=broken_llm)
assert pm_fb["narrative_source"] == "template_fallback" and "3 graded" in pm_fb["narrative"]
empty = weekly_post_mortem(week_entries, "2026-03-02")
assert empty["n_graded"] == 0 and "none graded" in empty["narrative"]
ok("post-mortem: deterministic facts, fake-LLM narrative grounded in them, template fallback")

# --- Tier A memory retrieval ------------------------------------------------------
mem_entries = [
    graded(0.8, "correct", symbol="AAA", action="buy", signed=0.05,
           at="2026-01-06T20:45:00+00:00", thesis="AAA earnings momentum"),
    graded(0.9, "incorrect", symbol="AAA", action="sell", signed=-0.08,
           mistake="overreaction_news", at="2026-01-07T20:45:00+00:00",
           thesis="AAA headline scare"),
    graded(0.7, "incorrect", symbol="BBB", action="buy", signed=-0.04,
           mistake="thesis_wrong", at="2026-01-08T20:45:00+00:00"),
    graded(0.6, "correct", symbol="CCC", action="hold", signed=0.02,
           at="2026-01-09T20:45:00+00:00"),
    {**graded(0.9, "correct", symbol="AAA", action="buy",
              at="2026-01-10T20:45:00+00:00"), "grades": {}},  # ungraded: excluded
]
lines = retrieve_memories(mem_entries, symbol="AAA", action="buy", k=3)
assert len(lines) == 3
assert "AAA buy" in lines[0], lines          # same symbol + same action first
assert "AAA sell" in lines[1], lines         # then same symbol
assert "BBB buy" in lines[2], lines          # then same action elsewhere
assert all("outcome" in ln and "lesson" in ln for ln in lines)
assert "overreaction_news" in lines[1]
by_mistake = retrieve_memories(mem_entries,
                               features={"mistake_class": "thesis_wrong"}, k=1)
assert "BBB" in by_mistake[0]
assert retrieve_memories(mem_entries, symbol="AAA", k=0) == []
ok("memory retrieval: graded only, same symbol > same action/mistake, outcome + lesson lines")

# --- Parameter guardrails ---------------------------------------------------------
few = [graded(0.8, "correct", at=f"2026-01-{6 + i:02d}T20:45:00+00:00")
       for i in range(5)]
blocked = propose_parameter_change("min_confidence", 0.5, 0.7, few)
assert blocked["status"] == "insufficient_samples" and blocked["n_graded"] == 5
assert blocked["requires_frank_approval"] is True
assert blocked["approved"] is False and blocked["applied"] is False
assert blocked["frank_approved"] is False and blocked["self_approved"] is False

# 30 graded: low-confidence calls lose, high-confidence calls win.
thirty = ([graded(0.55, "incorrect", signed=-0.02,
                  at=f"2026-01-{6 + i % 20:02d}T20:45:00+00:00")
           for i in range(15)]
          + [graded(0.85, "correct", signed=0.03,
                    at=f"2026-02-{1 + i % 20:02d}T20:45:00+00:00")
             for i in range(15)])
proposal = propose_parameter_change("min_confidence", 0.5, 0.7, thirty,
                                    rationale="low-confidence calls lose")
assert proposal["status"] == "shadow", "enough samples still only reaches shadow"
shadow = shadow_evaluate(proposal, thirty)
assert shadow["simulable"] and shadow["actual"]["n"] == 30
assert shadow["would_be"]["n"] == 15 and shadow["excluded"]["n"] == 15
assert shadow["delta_mean_signed_excess"] > 0
assert shadow["status"] == "awaiting_frank_approval"
assert shadow["approved"] is False and shadow["applied"] is False
assert shadow["proposal"]["status"] == "awaiting_frank_approval"
assert shadow["proposal"]["applied"] is False
assert proposal["status"] == "shadow", "shadow_evaluate must not mutate the proposal"

# A filter that removes the winners must not be proposed to Frank.
reversed_thirty = ([graded(0.55, "correct", signed=0.03,
                           at=f"2026-01-{6 + i % 20:02d}T20:45:00+00:00")
                    for i in range(15)]
                   + [graded(0.85, "incorrect", signed=-0.02,
                             at=f"2026-02-{1 + i % 20:02d}T20:45:00+00:00")
                      for i in range(15)])
worse = shadow_evaluate(proposal, reversed_thirty)
assert worse["delta_mean_signed_excess"] < 0 and worse["status"] == "shadow"
assert worse["verdict"] == "shadow_worse_than_actual_do_not_propose"

# Shadow on too few samples stays blocked; unknown families stay in shadow.
assert shadow_evaluate(proposal, few)["status"] == "insufficient_samples"
opaque = propose_parameter_change("news_lookback_days", 3, 5, thirty)
opaque_shadow = shadow_evaluate(opaque, thirty)
assert opaque_shadow["simulable"] is False and opaque_shadow["status"] == "shadow"

# Sizing cap replay.
sized = [graded(0.8, "incorrect", signed=-0.04, weight=0.20,
                at=f"2026-01-{6 + i % 20:02d}T20:45:00+00:00") for i in range(15)] \
      + [graded(0.8, "correct", signed=0.02, weight=0.05,
                at=f"2026-02-{1 + i % 20:02d}T20:45:00+00:00") for i in range(15)]
cap = propose_parameter_change("max_position_weight", 0.25, 0.10, sized)
cap_shadow = shadow_evaluate(cap, sized)
assert cap_shadow["simulable"] and cap_shadow["delta_mean_signed_excess"] > 0
assert cap_shadow["status"] == "awaiting_frank_approval"
assert cap_shadow["applied"] is False

# Rollback is a record for Frank, never an execution.
rb = rollback_record(cap, reason="shadow results did not hold live")
assert rb["revert_to"] == 0.25 and rb["revert_from"] == 0.10
assert rb["requires_frank_approval"] is True and rb["applied"] is False
assert rb["was_applied"] is False and "max_position_weight" in rb["instruction"]
assert rb["steps"] and "Frank" in rb["steps"][0]

# No self-approval surface exists at all.
assert not hasattr(learning, "apply_parameter_change")
for bad in (lambda: propose_parameter_change("min_confidence", 0.7, 0.7, thirty),
            lambda: propose_parameter_change("min_confidence", 0.5, 0.7, thirty,
                                             min_samples=0)):
    try:
        bad()
        raise AssertionError("invalid proposal must raise")
    except ValueError:
        pass
ok("guardrails: min samples block, shadow before Frank, never self-approved/applied, rollback record")

print("\nAll Phase 1 learning tests passed.")
