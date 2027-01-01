# vLLM performance-serving environment.
# See docs/adr/0001-dual-dependency-environments.md for why this is a
# separate image from training.Dockerfile rather than a combined one.
#
# Reproduces the exact stack already verified working on the Charter GPU
# box (physical-ai-benchmarks-hardware-manifest.json, /workspace/venv-vllm).

FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Requires a real Python >=3.11.0 final (not Ubuntu 22.04's frozen 3.11.0rc1
# package — see training.Dockerfile's comment on why that matters). Using
# deadsnakes for a genuine Python 3.12 build, matching what vLLM 0.34 itself
# requires and what was verified on the Charter box.
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common curl ca-certificates git \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3.12-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv /workspace/venv-vllm
ENV PATH="/workspace/venv-vllm/bin:${PATH}"

WORKDIR /workspace

RUN pip install --upgrade pip \
    && pip install \
        torch==2.14.0 torchvision==0.29.0 torchaudio==2.11.0 \
        --index-url https://download.pytorch.org/whl/cu128 \
    && pip install \
        transformers==5.22.2 \
        timm==1.0.31 \
        vllm==0.34.0

COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
RUN pip install . && pip check && gpuiq-bench --help

CMD ["/bin/bash"]
