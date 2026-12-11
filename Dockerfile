FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SIGAP_DATA=/app/data \
    SIGAP_DB=/app/artifacts/sigap.db \
    SIGAP_TRACES=/app/artifacts/traces.jsonl

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY data ./data
RUN mkdir -p /app/artifacts

RUN useradd --create-home --uid 10001 sigap && chown -R sigap:sigap /app
USER sigap

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"

CMD ["uvicorn", "sigap.api:app", "--host", "0.0.0.0", "--port", "8000"]
