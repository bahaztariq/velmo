# Classic ML engine worker: scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, ONNX.
# Built from the repository root because the engine depends on the shared kerniq-api package.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir "uv>=0.11,<0.12"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_CACHE_DIR=/root/.cache/uv
WORKDIR /src

COPY apps/api/pyproject.toml apps/api/uv.lock apps/api/README.md apps/api/
COPY apps/api/src apps/api/src
COPY engines/classic-ml/pyproject.toml engines/classic-ml/uv.lock engines/classic-ml/README.md engines/classic-ml/
WORKDIR /src/engines/classic-ml
# Install from the lockfile, minus the CUDA wheels XGBoost pulls in (NCCL, only used for
# multi-GPU training): about 200 MB of the image for nothing on CPU or single-GPU hosts.
RUN --mount=type=cache,target=/root/.cache/uv,id=kerniq-uv uv export --frozen --no-dev --no-emit-project --no-hashes -o /tmp/requirements.txt \
 && grep -vE '^(nvidia-|cuda-|triton)' /tmp/requirements.txt > /tmp/requirements-cpu.txt \
 && uv venv .venv && uv pip install --python .venv/bin/python --no-deps -r /tmp/requirements-cpu.txt
COPY engines/classic-ml/src src
RUN --mount=type=cache,target=/root/.cache/uv,id=kerniq-uv uv pip install --python .venv/bin/python --no-deps -e .

RUN useradd --create-home --uid 1000 kerniq && mkdir -p /var/lib/kerniq && chown kerniq /var/lib/kerniq
USER kerniq
ENV PATH="/src/engines/classic-ml/.venv/bin:$PATH" KERNIQ_WORKER_CONCURRENCY=2
CMD ["sh", "-c", "celery -A kerniq_classic.worker worker -Q classic -n classic@%h --concurrency=${KERNIQ_WORKER_CONCURRENCY} --loglevel=INFO"]
