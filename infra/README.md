# MulBio Infrastructure (`infra/`)

VM-level observability and Google Cloud Platform configuration templates for running MulBio ETL and training workloads on Google Compute Engine (GCE).

> **Note:** Stateless inference API code for Cloud Run lives separately under `cloud_api/`. This directory holds host-level logging, monitoring, and dashboard definitions for training VMs.

## Directory Layout

```text
infra/
├── README.md
└── cloud_logging/
    ├── ops_agent_mulbio.yaml         # Google Cloud Ops Agent config for logs/mulbio_jobs.jsonl
    ├── setup_cloud_console.sh        # One-command VM setup (Ops Agent + metrics + dashboard)
    ├── dashboard_mulbio_jobs.json    # Cloud Monitoring dashboard ("MulBio Training & ETL Jobs")
    └── metrics/
        ├── mulbio_job_events.json    # Counter metric (status, job_name, target_key)
        ├── mulbio_subjects_done.json # Distribution metric (subjects/shards/epochs processed)
        └── mulbio_progress_pct.json  # Distribution metric (0-100% completion)
```

## How It Works

1. **Structured Event Emission (`mulbio-submit`):** Every detached job launched via `mulbio-submit` (`scripts/submit_job.py`) pipes output through `scripts/watch_job_progress.py`. This keeps your normal `logs/<job>_<timestamp>.log` file intact for `tail -f` while appending structured JSON-Lines events (`SUBMITTED`, `RUNNING`, throttled `PROGRESS`, `SUCCEEDED`, `FAILED`, `TERMINATED`) to `logs/mulbio_jobs.jsonl`.
2. **Log Shipping (Ops Agent):** Google Cloud Ops Agent tails `logs/mulbio_jobs.jsonl`, parses each line into `jsonPayload`, and promotes `jsonPayload.severity` to top-level Cloud Logging severity (`INFO`, `WARNING`, `ERROR`).
3. **Metrics & Dashboards:** Three logs-based metrics feed the `MulBio Training & ETL Jobs` Cloud Monitoring dashboard, which is viewable in both the Google Cloud Console and the Google Cloud mobile app.

## Prerequisites

* A GCE VM (e.g., `ml-training-vm`) with the `gcloud` CLI authenticated and a default project configured (`gcloud config set project <PROJECT_ID>`).
* The VM's service account must have:
  * `roles/logging.logWriter` (to ship logs via Ops Agent)
  * `roles/logging.configWriter` and `roles/monitoring.editor` (only needed when running `setup_cloud_console.sh` to create/update metrics and dashboards)
* `logs/` must be traversable by `root` (Ops Agent runs as `root` by default).

## Quick Setup

Run the setup script from the repository root on your GCE VM:

```bash
bash infra/cloud_logging/setup_cloud_console.sh
```

The script will:
1. Install Google Cloud Ops Agent if it is not already installed.
2. Render `ops_agent_mulbio.yaml` with your repository's exact `logs/mulbio_jobs.jsonl` path into `/etc/google-cloud-ops-agent/config.yaml` and restart `google-cloud-ops-agent`.
3. Create or update the three logs-based metrics in `infra/cloud_logging/metrics/`.
4. Import the Cloud Monitoring dashboard from `infra/cloud_logging/dashboard_mulbio_jobs.json`.

## Verification

1. **Emit a smoke-test event:**
   ```bash
   python3 scripts/watch_job_progress.py --emit-event \
     --job-id test_smoke --job-name smoke_check \
     --target-key other --status SUCCEEDED --exit-code 0
   ```
2. **Check Ops Agent status:**
   ```bash
   sudo systemctl status google-cloud-ops-agent --no-pager
   ```
3. **Query in Logs Explorer (or the Google Cloud mobile app):**
   ```text
   resource.type="gce_instance"
   logName:"logs/mulbio_jobs"
   ```

## Mobile Failure Alerts (Optional)

To receive push notifications in the Google Cloud mobile app whenever a detached job fails:

1. Open **Logging → Logs Explorer** and run:
   ```text
   resource.type="gce_instance"
   logName:"logs/mulbio_jobs"
   jsonPayload.status="FAILED"
   ```
2. Click **Create alert**, name the policy (e.g., `MulBio Job Failed`), and attach your Cloud Console mobile app or email notification channel.