# Meridian — proactive investment agent (paper trading)

Flask + Firestore + Vertex AI (Gemini) + Alpaca **paper** trading. Meridian
maintains independently-tracked paper portfolios, recalibrates them on a
schedule, and watches holdings mid-day for thesis-breaking news. Every
decision is journaled with its thesis, cited sources, confidence and sizing
so it can be graded later (the learning system builds on this in Phase 1+).

**Paper trading only.** Nothing here authorises live-money trading.

## Architecture

- `web_ui.py` — Flask app: portfolio pages, launch/recalibrate/close,
  scheduled endpoints (`/portfolios/recalibrate_due`,
  `/portfolios/proactive_check`), approval flow, `/healthz`.
- `proactive_recal.py` — mid-day news watch: evidence, model verdicts,
  corroboration + approval gate, stops, decision journal entries.
- `evidence.py` — provenance (article records), news sanitisation,
  corroboration rule, approval policy, journal schema, freshness labels.
- `rulebook.py` / `mandate_allocator.py` — scoring (momentum/quality/value/
  LLM read) and inverse-volatility allocation.
- `claude_reasoning.py` / `llm.py` — LLM desks; Gemini on Vertex behind an
  Anthropic-shaped shim. Decision calls are temperature 0.
- `alpaca_clients.py` — Alpaca paper trading + market/news data. Price feed
  is **IEX, pinned in code and disclosed in the UI with as-of timestamps**.
- `portfolio_store.py` — Firestore ledgers, news verdicts, run log.
- `scheduler_health.py` + `deploy/` — scheduler definitions as code,
  missed-run detection, cost controls.

## Guardrails (Phase 0 P0 gate)

- Server-side auth + CSRF on destructive actions; scheduled endpoints fail
  closed without their token secret.
- No unsourced decision: news verdicts must quote a headline we showed the
  model; a thesis-breaking sell on a single uncorroborated source is
  "hold pending corroboration", never a trade.
- Frank approves thesis-breaking sells and any trade over 10% of portfolio
  value (pending-approval flow on the portfolio page).
- No silent stale data: a missing quote renders unknown/stale and is
  excluded from value, never shown at entry price.
- Per-verdict confidence (no collapsed headline number); idle cash % and
  its reason are shown (T-bill sweep is Phase 1).

## Tests

Offline, fakes only — no credentials, no network trading:

```
python test_p0_3_auth.py test_proactive_recal.py test_phase0.py  # etc.
for t in test_*.py; do python "$t" || break; done   # test_agent.py needs a deployed agent
python proactive_recal.py   # module self-tests
```

## Redeploy runbook (GCP project meridian-508414)

Prerequisites: Phase 0 acceptance tests pass; secrets present in Secret
Manager (`recalibrate-token`, `daytrade-token`, Alpaca paper keys, admin
credentials — verify names, never commit values); budget alert set
(deploy/COST-CONTROLS.md, US$25/month at 50/80/100%).

1. Deploy `meridian-web-ui` to Cloud Run with `--min-instances=0`.
   Smoke test: page loads, auth enforced (unauthenticated POST to
   close/liquidate → 401/403), prices show as-of + IEX disclosure,
   `/healthz` responds.
2. Recreate/verify scheduler jobs from `deploy/scheduler.yaml`
   (`deploy/setup_scheduler.sh`, created paused).
3. Resume `meridian-daily-recalibrate`; watch the first run end to end
   (run log via `/healthz`, decision journal, billing).
4. Resume `meridian-proactive-recal`; watch the first mid-day check.
5. Resume `meridian-daytrade-open` LAST, after a clean week of the others.
6. First week: daily check of run logs, journal entries, GCP billing vs
   the US$25 cap.

Rollback: pause schedulers first, then delete the service. Firestore data
and secrets stay.
