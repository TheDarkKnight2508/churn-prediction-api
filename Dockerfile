FROM python:3.11-slim

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir .

COPY artifacts/model.joblib artifacts/model.joblib

ENV CHURN_ARTIFACTS_DIR=/app/artifacts

EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn churn.api:app --host 0.0.0.0 --port ${PORT:-8000}"]