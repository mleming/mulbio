#!/bin/sh
set -eu

# Fail fast with a clear message if required Cloud Run env vars are missing
: "${BACKEND_STORE_URI:?Set BACKEND_STORE_URI}"
: "${AUTH_DATABASE_URI:?Set AUTH_DATABASE_URI}"
: "${ARTIFACT_ROOT:?Set ARTIFACT_ROOT}"
: "${MLFLOW_ADMIN_USER:?Set MLFLOW_ADMIN_USER}"
: "${MLFLOW_ADMIN_PASSWORD:?Set MLFLOW_ADMIN_PASSWORD}"
: "${MLFLOW_FLASK_SERVER_SECRET_KEY:?Set MLFLOW_FLASK_SERVER_SECRET_KEY}"

echo "[entrypoint] Waiting for Cloud SQL Unix socket (if configured)..."
python3 - << 'PY'
import configparser
import os
import time
from urllib.parse import urlparse, parse_qs

backend_uri = os.environ["BACKEND_STORE_URI"]
qs = parse_qs(urlparse(backend_uri).query)
if "host" in qs and qs["host"][0].startswith("/cloudsql/"):
    sock_file = os.path.join(qs["host"][0], ".s.PGSQL.5432")
    for _ in range(30):
        if os.path.exists(sock_file):
            print(f"[entrypoint] Cloud SQL socket ready at {sock_file}")
            break
        time.sleep(0.5)
    else:
        print(f"[entrypoint] Warning: socket {sock_file} not seen after 15s, continuing...")

cfg = configparser.RawConfigParser()
cfg["mlflow"] = {
    "default_permission": "READ",
    "database_uri": os.environ["AUTH_DATABASE_URI"],
    "admin_username": os.environ["MLFLOW_ADMIN_USER"],
    "admin_password": os.environ["MLFLOW_ADMIN_PASSWORD"],
    "authorization_function": "mlflow.server.auth:authenticate_request_basic_auth",
}
with open("/tmp/basic_auth.ini", "w", encoding="utf-8") as f:
    cfg.write(f)
print("[entrypoint] Wrote /tmp/basic_auth.ini")
PY

export MLFLOW_AUTH_CONFIG_PATH="/tmp/basic_auth.ini"
export GUNICORN_CMD_ARGS="--timeout 120 --access-logfile - --error-logfile -"

python3 - << 'PY'
import os
import subprocess
from sqlalchemy import create_engine, inspect

uri = os.environ["BACKEND_STORE_URI"]
engine = create_engine(uri)
with engine.connect() as conn:
    tables = inspect(conn).get_table_names()
print(f"[entrypoint] Connected to mlflowdb ({len(tables)} existing tables).")
if "alembic_version" in tables:
    print("[entrypoint] Existing schema detected; running mlflow db upgrade...")
    subprocess.run(["mlflow", "db", "upgrade", uri], check=True)
PY

echo "[entrypoint] Starting mlflow server on port ${PORT:-8080}..."
exec mlflow server \
  --app-name basic-auth \
  --host 0.0.0.0 \
  --port "${PORT:-8080}" \
  --backend-store-uri "${BACKEND_STORE_URI}" \
  --default-artifact-root "${ARTIFACT_ROOT}" \
  --workers 1