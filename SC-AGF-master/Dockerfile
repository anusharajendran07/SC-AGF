FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser

COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[ml,global-parsers,prod]" && \
    mkdir -p /app/data /app/models /app/results && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=3); assert r.status == 200"

CMD ["uvicorn", "ifg.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
