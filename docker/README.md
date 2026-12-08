# Docker environments

Two images, matching the two separate dependency environments in
[docs/adr/0001-dual-dependency-environments.md](../docs/adr/0001-dual-dependency-environments.md):

- `training.Dockerfile` — HuggingFace-reference / training stack (Python 3.11, torch 2.9.1).
- `vllm-serving.Dockerfile` — vLLM performance-serving stack (Python 3.12, torch 2.14.0, vLLM 0.34.0).

## GPU access

Both images need GPU access at container run time, e.g.:

```bash
docker run --gpus all -it gpuiq-bench/training:latest
```

## Nsight Compute / kernel-level profiling (Track F)

If you plan to run Nsight Compute (`ncu`) inside a container, add
`--cap-add=SYS_ADMIN` when running it. Docker drops `CAP_SYS_ADMIN` from
containers by default regardless of the user running inside, which causes
`ERR_NVGPUCTRPERM` even when the NVIDIA driver's own `RmProfilingAdminOnly`
setting would otherwise allow it, and even when running as root inside the
container. This was confirmed directly (not assumed) during this project's
2026-12-08 environment hardening pass — installing `ncu` alone was not
sufficient; the missing capability was the actual blocker. No host-wide
driver or security setting needs to change:

```bash
docker run --gpus all --cap-add=SYS_ADMIN -it gpuiq-bench/training:latest
```

Install Nsight Compute inside the running container as needed, e.g.:

```bash
apt-get update && apt-get install -y cuda-nsight-compute-12-8
```

(match the `cuda-nsight-compute-<major>-<minor>` package to the image's CUDA
toolkit version; this project verified `cuda-nsight-compute-12-8` against
both Dockerfiles' CUDA 12.8 base image).
