FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

# Install CPU PyTorch first to keep the Cloud Run container lightweight & fast-booting
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY cloud_api/ ./cloud_api/

RUN pip install --no-cache-dir ".[api]"

EXPOSE 8080

CMD ["uvicorn", "cloud_api.main:app", "--host", "0.0.0.0", "--port", "8080"]
