#!/usr/bin/env bash
# Configure Google Cloud Ops Agent, Logs-Based Metrics, and Monitoring Dashboard
# for `mulbio-submit` structured job logs on a GCE training VM.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CLOUD_LOG_PATH="${REPO_ROOT}/logs/mulbio_jobs.jsonl"
INFRA_DIR="${REPO_ROOT}/infra/cloud_logging"

mkdir -p "${REPO_ROOT}/logs"
touch "${CLOUD_LOG_PATH}"

echo "[1/4] Checking Google Cloud Ops Agent..."
if ! systemctl list-unit-files | grep -q "^google-cloud-ops-agent.service"; then
  curl -sSO https://dl.google.com/cloudagents/add-google-cloud-ops-agent-repo.sh
  sudo bash add-google-cloud-ops-agent-repo.sh --also-install
  rm -f add-google-cloud-ops-agent-repo.sh
fi

echo "[2/4] Writing /etc/google-cloud-ops-agent/config.yaml for ${CLOUD_LOG_PATH}..."
sudo tee /etc/google-cloud-ops-agent/config.yaml >/dev/null <<EOF
logging:
  receivers:
    mulbio_jobs:
      type: files
      include_paths:
        - ${CLOUD_LOG_PATH}
      record_log_file_path: true
  processors:
    parse_mulbio_json:
      type: parse_json
      time_key: timestamp
      time_format: "%Y-%m-%dT%H:%M:%S.%f%z"
    set_mulbio_severity:
      type: modify_fields
      fields:
        severity:
          move_from: jsonPayload.severity
  service:
    pipelines:
      mulbio_pipeline:
        receivers:
          - mulbio_jobs
        processors:
          - parse_mulbio_json
          - set_mulbio_severity
EOF

sudo systemctl restart google-cloud-ops-agent
sudo systemctl is-active --quiet google-cloud-ops-agent
echo "  [OK] google-cloud-ops-agent is active."

echo "[3/4] Creating/updating Cloud Logging logs-based metrics..."
for metric_file in "${INFRA_DIR}"/metrics/*.json; do
  metric_name="$(basename "${metric_file}" .json)"
  if gcloud logging metrics describe "${metric_name}" >/dev/null 2>&1; then
    gcloud logging metrics update "${metric_name}" --config-from-file="${metric_file}"
  else
    gcloud logging metrics create "${metric_name}" --config-from-file="${metric_file}"
  fi
done

echo "[4/4] Creating Cloud Monitoring dashboard..."
gcloud monitoring dashboards create --config-from-file="${INFRA_DIR}/dashboard_mulbio_jobs.json"

echo ""
echo "Setup complete! Send a test event with:"
echo "  python3 scripts/watch_job_progress.py --emit-event --job-id test_smoke --job-name smoke_check --status SUCCEEDED --exit-code 0"
echo ""
echo "Cloud Logging / Mobile App LQL filter:"
echo '  resource.type="gce_instance" AND logName:"logs/mulbio_jobs"'
