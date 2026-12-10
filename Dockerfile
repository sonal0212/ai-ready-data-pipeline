FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[pdf,pgvector]"

COPY config ./config

RUN useradd --create-home appuser && mkdir -p /app/data /app/artifacts && chown -R appuser /app
USER appuser

EXPOSE 8000

# Seed synthetic data, run the pipeline once, then serve the API.
CMD ["sh", "-c", "pipeline seed && pipeline run && pipeline serve --host 0.0.0.0 --port 8000"]
