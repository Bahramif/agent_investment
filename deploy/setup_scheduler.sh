#!/usr/bin/env bash
# Recreate Meridian's Cloud Scheduler jobs from deploy/scheduler.yaml.
# Jobs are created PAUSED. Requires: gcloud authenticated as Frank,
# SERVICE_URL set, RECALIBRATE_TOKEN read from Secret Manager by Frank
# (never committed). Paper trading only.
set -euo pipefail
: "${SERVICE_URL:?set SERVICE_URL to the meridian-web-ui Cloud Run URL}"
: "${RECALIBRATE_TOKEN:?set RECALIBRATE_TOKEN from Secret Manager (recalibrate-token)}"
PROJECT="${PROJECT:-meridian-508414}"; LOCATION="${LOCATION:-us-central1}"
create_http() {  # name schedule path
  gcloud scheduler jobs create http "$1" --project "$PROJECT" --location "$LOCATION" \
    --schedule "$2" --time-zone "America/New_York" \
    --uri "${SERVICE_URL}$3" --http-method POST \
    --headers "X-Recalibrate-Token=${RECALIBRATE_TOKEN}" || true
  gcloud scheduler jobs pause "$1" --project "$PROJECT" --location "$LOCATION" || true
}
create_http meridian-daily-recalibrate "45 15 * * 1-5" /portfolios/recalibrate_due
create_http meridian-proactive-recal   "30 12 * * 1-5" /portfolios/proactive_check
echo "Created PAUSED. Resume one at a time per README redeploy runbook."
echo "Daytrade job (meridian-daytrade-open) is a Cloud Run Job trigger; resume it last."
