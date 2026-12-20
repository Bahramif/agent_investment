# Cost controls (Phase 0) — CA$25/month budget alert

Frank's decision (Dec 20, 2026): ~US$25/month GCP budget with alerts at
50/80/100%, Cloud Run min instances = 0. Created Dec 20, 2026 as
"Meridian $25 Monthly Budget Alert" scoped to project
`meridian-508414` — the billing account is CAD, so the alert is
**CA$25/month** (slightly tighter than US$25), thresholds 50/80/100%,
email to billing admins and project owners/admins; spend at creation
was $4.75 / $25.00. To recreate: Billing → Budgets & alerts → Create
budget → project `meridian-508414`, amount 25/month, thresholds
50/80/100%.

Deploy (the service account flag is required for Secret Manager access;
without it the app fails with Service Unavailable — verified Dec 20):

```
gcloud run deploy meridian-web-ui --source . \
  --project meridian-508414 --region us-central1 \
  --service-account meridian-webui@meridian-508414.iam.gserviceaccount.com \
  --min-instances=0 --allow-unauthenticated --timeout=900 --memory=1Gi
```

1. Budget alert: as above; check it still exists before resuming jobs.
2. Cloud Run min instances 0 (deploy flag above) so meridian-web-ui
   bills only while running.
3. Scheduler cadence: weekday-only, two HTTP checks/day + daytrade job
   (deploy/scheduler.yaml). No weekend/holiday wakeups beyond the
   endpoints' market-closed short-circuit.
4. First-week check: Billing → Reports daily vs the CA$25 cap; Vertex AI
   call count in Cloud Logging (`[llm]` lines) is the main variable cost.
