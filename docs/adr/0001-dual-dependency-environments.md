# ADR-0001: Keep training and vLLM-serving dependency environments separate

**Status:** Accepted
**Date:** 2026-12-08

## Context

The reference (HuggingFace/training-style) code path and the vLLM serving
path require incompatible dependency versions:

- Training path: `torch==2.9.1+cu128`, `transformers==4.40.1`, `timm==1.0.31`,
  Python 3.11 — required because OpenVLA's training code
  (`prismatic/vla/datasets`, `dlimp`, TensorFlow-based RLDS loading) pins to
  an older `transformers` and has a documented timm-version allowlist bug.
- vLLM serving path: `torch==2.14.0`, `transformers==5.22.2`, `vllm==0.34.0`,
  Python 3.12 — vLLM 0.34's native OpenVLA model implementation requires a
  much newer `transformers` and vLLM's own dependency chain.

These two stacks were already built, debugged, and verified independently
during the Dec 2–7 2026 benchmark sessions on the Charter GPU box (see
`results/historical/` for the artifacts produced using them). Attempting to
unify them into a single environment would mean re-fighting already-solved
version conflicts (timm/torchvision ABI breakage, TensorFlow/dlimp GPU
double-registration, Python 3.11.0rc1's missing `sys.get_int_max_str_digits`)
for no benefit, since the two code paths never need to run in the same
process.

## Decision

Maintain two separate, explicit dependency environments:

- `docker/training.Dockerfile` → installs the training/HuggingFace-reference
  stack.
- `docker/vllm-serving.Dockerfile` → installs the vLLM performance-serving
  stack.

`pyproject.toml` mirrors this with two optional-dependency groups
(`[project.optional-dependencies] training = [...]` and `serving-vllm = [...]`)
rather than one combined dependency list. The common `gpuiq_bench` package
code (CLI, schemas, statistics, reporting) has no hard dependency on either
stack and imports model/serving adapters lazily, so it works regardless of
which environment it's running in.

## Consequences

- Benchmarks that compare a reference (HF) implementation against a vLLM
  implementation must run as two separate processes/containers and compare
  via the shared experiment-manifest/result-schema layer, not via in-process
  function calls across the two stacks.
- Adding a new model or serving backend requires deciding which environment
  it belongs to (or introducing a third one) rather than assuming a single
  universal environment.
- This mirrors, and is traceable back to, the real environment already
  proven on the Charter box (`/workspace/venv` and `/workspace/venv-vllm`
  inside `gpuiq-vlm-benchmark-dev-ncu`) — see
  `physical-ai-benchmarks-hardware-manifest.json` in the architecture
  review handoff for the exact pinned versions this ADR is built from.
