# Fine-tuning engine: Transformers, PEFT, TRL; bitsandbytes for QLoRA and, optionally, Unsloth (both need an NVIDIA GPU).
# Built from the repository root because the engine depends on the shared kerniq-api package.
FROM python:3.12-slim
ARG LLAMA_CPP_REF=master
ARG INSTALL_UNSLOTH=0
# cpu (default): small CPU torch, no bitsandbytes. gpu: CUDA torch and bitsandbytes for QLoRA.
ARG TORCH_VARIANT=cpu
RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir "uv>=0.11,<0.12"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_CACHE_DIR=/root/.cache/uv
WORKDIR /src

COPY apps/api/pyproject.toml apps/api/uv.lock apps/api/README.md apps/api/
COPY apps/api/src apps/api/src
COPY engines/finetune/pyproject.toml engines/finetune/uv.lock engines/finetune/README.md engines/finetune/
WORKDIR /src/engines/finetune
RUN --mount=type=cache,target=/root/.cache/uv,id=kerniq-uv uv sync --frozen --no-dev --extra "${TORCH_VARIANT}" --no-install-project
COPY engines/finetune/src src
RUN --mount=type=cache,target=/root/.cache/uv,id=kerniq-uv uv sync --frozen --no-dev --extra "${TORCH_VARIANT}"

# GGUF export uses llama.cpp's converter and its gguf package.
RUN --mount=type=cache,target=/root/.cache/uv,id=kerniq-uv git clone --depth 1 --branch "${LLAMA_CPP_REF}" https://github.com/ggml-org/llama.cpp /opt/llama.cpp \
 && uv pip install --python .venv/bin/python /opt/llama.cpp/gguf-py
RUN --mount=type=cache,target=/root/.cache/uv,id=kerniq-uv if [ "$INSTALL_UNSLOTH" = "1" ]; then uv pip install --python .venv/bin/python unsloth; fi

RUN useradd --create-home --uid 1000 kerniq && mkdir -p /var/lib/kerniq && chown kerniq /var/lib/kerniq
USER kerniq
ENV PATH="/src/engines/finetune/.venv/bin:$PATH" KERNIQ_WORKER_CONCURRENCY=1 KERNIQ_LLAMA_CPP=/opt/llama.cpp \
    HF_HOME=/var/lib/kerniq/models/huggingface HF_HUB_DISABLE_TELEMETRY=1
CMD ["sh", "-c", "celery -A kerniq_finetune.worker worker -Q finetune -n finetune@%h --concurrency=${KERNIQ_WORKER_CONCURRENCY} --loglevel=INFO"]
