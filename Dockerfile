FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY wafbench ./wafbench
COPY configs ./configs

RUN pip install --upgrade pip && \
    pip wheel --wheel-dir /wheels --no-deps . && \
    pip install --prefix=/install .

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WAFBENCH_MODEL_DIR=/app/artifacts/models/tfidf_lr \
    WAFBENCH_HOST=0.0.0.0 \
    WAFBENCH_PORT=8000

WORKDIR /app

COPY --from=builder /install /usr/local
COPY configs ./configs

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["sh", "-c", "wafbench serve --model-dir ${WAFBENCH_MODEL_DIR} --host ${WAFBENCH_HOST} --port ${WAFBENCH_PORT}"]
