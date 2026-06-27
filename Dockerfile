FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .

RUN pip install --no-cache-dir uv && \
    uv pip install --system -r pyproject.toml

COPY . .

RUN mkdir -p /app/data /app/logs /app/data/uploads /app/data/vectors /app/data/embeddings_cache

ENV PYTHONPATH=/app
ENV CONFIG_PATH=/app/config/settings.yaml

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
