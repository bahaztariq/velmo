# Keras deep learning engine (TensorFlow backend): network builder runs, checkpoints, SavedModel export.
# Built from the repository root because the engine depends on the shared kerniq-api package.
# The same image serves CPU and GPU hosts; on GPU hosts compose reserves the NVIDIA devices.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir "uv>=0.11,<0.12"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_CACHE_DIR=/root/.cache/uv
WORKDIR /src

COPY apps/api/pyproject.toml apps/api/uv.lock apps/api/README.md apps/api/
COPY apps/api/src apps/api/src
COPY engines/keras/pyproject.toml engines/keras/uv.lock engines/keras/README.md engines/keras/
WORKDIR /src/engines/keras
RUN --mount=type=cache,target=/root/.cache/uv,id=kerniq-uv uv sync --frozen --no-dev --no-install-project
COPY engines/keras/src src
RUN --mount=type=cache,target=/root/.cache/uv,id=kerniq-uv uv sync --frozen --no-dev

RUN useradd --create-home --uid 1000 kerniq && mkdir -p /var/lib/kerniq && chown kerniq /var/lib/kerniq
USER kerniq
ENV PATH="/src/engines/keras/.venv/bin:$PATH" KERNIQ_WORKER_CONCURRENCY=1
CMD ["sh", "-c", "celery -A kerniq_keras.worker worker -Q tensorflow -n keras@%h --concurrency=${KERNIQ_WORKER_CONCURRENCY} --loglevel=INFO"]
