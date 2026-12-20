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
  `/portfolios/proactive_check`), approval flow, `/health` (alias `/healthz`; Google's
  frontend intercepts `/healthz` on run.app, so use `/health`).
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
(deploy/COST-CONTROLS.md; created Dec 20, 2026 as CA$25/month — the
billing account is CAD — at 50/80/100%, spend then $4.75).

1. Deploy `meridian-web-ui` to Cloud Run from source:

   ```
   gcloud run deploy meridian-web-ui --source . \
     --project meridian-508414 --region us-central1 \
     --service-account meridian-webui@meridian-508414.iam.gserviceaccount.com \
     --min-instances=0 --allow-unauthenticated --timeout=900 --memory=1Gi
   ```

   The `--service-account` flag is required: without it the service runs
   as the default compute account, Secret Manager access is denied, and
   the app returns Service Unavailable (verified Dec 20, 2026). Read
   pages are public by design; destructive actions are admin+CSRF gated.
   Smoke test: page loads, auth enforced (unauthenticated POST to
   /execute → 403), prices show as-of + IEX disclosure, `/health`
   responds (`/healthz` is intercepted by Google's frontend on run.app).
2. Recreate/verify scheduler jobs from `deploy/scheduler.yaml`
   (`deploy/setup_scheduler.sh`, created paused). Cadence: daily
   recalibrate weekdays 15:45 ET, proactive news check weekdays
   12:30 ET, daytrade open weekdays 09:25 ET (resume last).
3. Resume `meridian-daily-recalibrate`; watch the first run end to end
   (run log via `/health`, decision journal, billing).
4. Resume `meridian-proactive-recal`; watch the first mid-day check.
5. Resume `meridian-daytrade-open` LAST, after a clean week of the others.
6. First week: daily check of run logs, journal entries, GCP billing vs
   the CA$25 cap.

Rollback: pause schedulers first, then delete the service. Firestore data
and secrets stay.
