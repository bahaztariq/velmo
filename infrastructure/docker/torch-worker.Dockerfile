# PyTorch deep learning engine: network builder runs, checkpoints, TorchScript/ONNX/safetensors export.
# Built from the repository root because the engine depends on the shared kerniq-api package.
# TORCH_VARIANT=cpu (default) installs the small CPU build of torch; gpu installs the CUDA build
# (compose builds that one as worker-torch-gpu only on hosts with an NVIDIA GPU).
FROM python:3.12-slim
ARG TORCH_VARIANT=cpu
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir "uv>=0.11,<0.12"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_CACHE_DIR=/root/.cache/uv
WORKDIR /src

COPY apps/api/pyproject.toml apps/api/uv.lock apps/api/README.md apps/api/
COPY apps/api/src apps/api/src
COPY engines/torch/pyproject.toml engines/torch/uv.lock engines/torch/README.md engines/torch/
WORKDIR /src/engines/torch
RUN --mount=type=cache,target=/root/.cache/uv,id=kerniq-uv uv sync --frozen --no-dev --extra "${TORCH_VARIANT}" --no-install-project
COPY engines/torch/src src
RUN --mount=type=cache,target=/root/.cache/uv,id=kerniq-uv uv sync --frozen --no-dev --extra "${TORCH_VARIANT}"

RUN useradd --create-home --uid 1000 kerniq && mkdir -p /var/lib/kerniq && chown kerniq /var/lib/kerniq
USER kerniq
ENV PATH="/src/engines/torch/.venv/bin:$PATH" KERNIQ_WORKER_CONCURRENCY=1
CMD ["sh", "-c", "celery -A kerniq_torch.worker worker -Q torch -n torch@%h --concurrency=${KERNIQ_WORKER_CONCURRENCY} --loglevel=INFO"]
