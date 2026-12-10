# Lightweight API image: no CUDA or ML frameworks (those live in engine images).
FROM python:3.12-slim AS base
RUN pip install --no-cache-dir "uv>=0.11,<0.12"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY alembic.ini ./
COPY migrations ./migrations
RUN uv sync --frozen --no-dev

RUN useradd --create-home --uid 1000 kerniq && mkdir -p /var/lib/kerniq && chown kerniq /var/lib/kerniq
USER kerniq
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && uvicorn kerniq_api.main:app --host 0.0.0.0 --port 8000 --proxy-headers"]
