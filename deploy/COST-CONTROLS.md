# Cost controls (Phase 0) — US$25/month cap

Frank's decision (Dec 20, 2026): US$25/month GCP budget with alerts at
50/80/100%, Cloud Run min instances = 0. These steps need Frank's GCP
console/gcloud access; they cannot be done from the repo alone.

1. Budget alert (console): Billing → Budgets & alerts → Create budget →
   project `meridian-508414`, amount US$25/month, thresholds 50/80/100%,
   email notifications to Frank. Or:
   `gcloud billing budgets create --billing-account=<BILLING_ACCOUNT> --display-name=meridian-25 --budget-amount=25USD --filter-projects=projects/meridian-508414 --threshold-rule=percent=0.5 --threshold-rule=percent=0.8 --threshold-rule=percent=1.0`
2. Cloud Run min instances 0 (deploy flag): `--min-instances=0` on
   meridian-web-ui so it bills only while running.
3. Scheduler cadence: weekday-only, two HTTP checks/day + daytrade job
   (deploy/scheduler.yaml). No weekend/holiday wakeups beyond the
   endpoints' market-closed short-circuit.
4. First-week check: Billing → Reports daily vs the US$25 cap; Vertex AI
   call count in Cloud Logging (`[llm]` lines) is the main variable cost.
