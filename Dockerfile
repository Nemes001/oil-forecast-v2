# Build:  docker build -t oilfc-api .
# Run:    docker run --rm -p 7860:7860 oilfc-api
# Needs, before building: artifacts/vol_forecaster/ (python scripts/train_forecaster.py)
#                         data/prices.parquet        (created by any earlier backtest run)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Layer 1: third-party dependencies. Docker caches this layer, so it only rebuilds when
# requirements-serve.txt changes, not every time you edit code.
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# Layer 2: our package (dependencies are already installed, hence --no-deps).
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

# Layer 3: the trained model and a price snapshot used as the offline fallback.
COPY artifacts/vol_forecaster ./artifacts/vol_forecaster
COPY data/prices.parquet ./data/prices.parquet

# Run as an unprivileged user; the app only needs to write the data cache.
RUN useradd --create-home app && chown -R app:app /app
USER app

ENV OILFC_ARTIFACT_DIR=/app/artifacts/vol_forecaster \
    OILFC_PRICES_PATH=/app/data/prices.parquet \
    PORT=7860
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request as u; u.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '7860'))"

# Shell form so ${PORT} is expanded.
CMD uvicorn oilfc.api.main:app --host 0.0.0.0 --port ${PORT}
