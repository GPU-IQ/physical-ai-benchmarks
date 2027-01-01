# Training / HuggingFace-reference environment.
# See docs/adr/0001-dual-dependency-environments.md for why this is a
# separate image from vllm-serving.Dockerfile rather than a combined one.
#
# This reproduces the exact stack already verified working on the Charter
# GPU box (physical-ai-benchmarks-hardware-manifest.json, /workspace/venv),
# including the known, documented workarounds for real dependency conflicts
# hit during that verification. Do not "clean up" the install order below —
# each step exists because of a specific confirmed failure mode; see
# docs/known-issues.md for the root-cause writeup of each one.

FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Ubuntu 22.04's packaged python3.11 is permanently frozen at 3.11.0~rc1,
# which is missing sys.get_int_max_str_digits (landed in 3.11.0 final) and
# breaks torch._dynamo's polyfills loader. This is tolerated (not fixed) in
# the training image because the training stack (torch 2.9.1) does not
# require torch.compile/_dynamo in this project's usage; the vLLM image
# uses a real Python 3.12 instead, see vllm-serving.Dockerfile.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3.11-dev \
        git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3.11 -m venv /workspace/venv
ENV PATH="/workspace/venv/bin:${PATH}"

WORKDIR /workspace

# Install tensorflow-cpu (and its exact dependency chain) BEFORE dlimp.
# dlimp depends on plain `tensorflow`, which pip considers satisfied by
# tensorflow-cpu's package name collision in a way that silently reinstalls
# full GPU tensorflow on top, corrupting the install (two different wheel
# builds mixed in the same site-packages/tensorflow/ dir). Installing
# tensorflow-cpu first and then dlimp with --no-deps avoids this entirely.
RUN pip install --upgrade pip \
    && pip install \
        tensorflow-cpu==2.15.0 \
        tensorflow-datasets==4.9.3 \
        tensorflow-metadata==1.14.0 \
        "protobuf>=3.20.3,<4.24" \
        dm-tree array_record promise tensorflow_graphics

RUN pip install --no-deps git+https://github.com/moojink/dlimp_openvla.git

RUN pip install \
        torch==2.9.1 torchvision==0.24.1 torchaudio==2.11.0 \
        --index-url https://download.pytorch.org/whl/cu128

# timm must be >=1.0 for Blackwell (sm_120) compatible torchvision; OpenVLA's
# own modeling_prismatic.py has a stale exact-version allowlist that must be
# patched to accept 1.0.31 — see docs/known-issues.md for the patch and why
# it's required (not optional) on this hardware generation.
RUN pip install \
        transformers==4.40.1 \
        timm==1.0.31 \
        peft==0.11.1

COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
RUN pip install . && pip check && gpuiq-bench --help

CMD ["/bin/bash"]
