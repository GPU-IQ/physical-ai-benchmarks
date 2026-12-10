# GPU IQ Physical AI Benchmark Lab

An independent, open-source, research-grade benchmarking framework for
evaluating the performance, scalability, correctness, reliability, and
economics of Physical AI (vision-language-action / robotics) workloads on
shared, multi-tenant, and distributed GPU infrastructure.

**Status: v0.1 scaffold, pre-alpha.** This repository is under active
construction. See [docs/roadmap.md](docs/roadmap.md) for what is and isn't
implemented yet.

## Mission

Move beyond conventional LLM-serving metrics (tokens/sec, requests/sec) to
measure the operational requirements of robotic systems. The flagship
research question:

> How many heterogeneous robots can a shared GPU infrastructure platform
> economically support while maintaining model correctness, predictable
> inference latency, action deadlines, and acceptable physical task
> performance?

This project is technically independent from GPU IQ's commercial platform —
no dependency on its application, authentication system, customer
databases, marketplace, or proprietary APIs. See
[docs/adr/0001-dual-dependency-environments.md](docs/adr/0001-dual-dependency-environments.md)
for the dependency architecture.

## Mandatory engineering principles

- Scientific correctness takes precedence over performance optimization.
- Never optimize toward a predetermined commercial conclusion.
- Preserve unfavorable, failed, and inconclusive experimental results.
- Never fabricate, interpolate, or silently replace measured data.
- Clearly distinguish measured results, derived metrics, hypotheses,
  simulations, and theoretical projections.
- No bottleneck claims without profiling evidence; no physical-task claims
  from synthetic inference alone; no "secure multi-tenancy" claims from
  LoRA separation or GPU partitioning alone.
- Every published experiment must be independently reproducible.

See [CLAUDE.md](CLAUDE.md) for the full engineering-principles contract
this repository is built and reviewed against.

## Initial supported models

| Implementation | Purpose | Reference checkpoint? |
|---|---|---|
| Vanilla OpenVLA-7B — Hugging Face | Reference | yes |
| Vanilla OpenVLA-7B — vLLM | Optimized autoregressive baseline | no |
| OpenVLA-OFT — Hugging Face | Reference correctness implementation | yes |
| OpenVLA-OFT — custom vLLM | Existing experimental implementation | partial — see [Track A results](results/track-a-libero-spatial-correctness-2026-12-10/RESULTS.md): a real, confirmed success-rate gap vs. the reference implementation on the same weights, not yet fully root-caused |
| OpenVLA-OFT — optimized vLLM | Batched and profiled target | not yet implemented |

Run `gpuiq-bench list-models` for the live registry
(`configs/models/*.yaml`).

## Hardware requirements

Developed and verified on 2× NVIDIA RTX PRO 6000 Blackwell (96GB each).
Single-GPU development is supported; some tracks (P: dual-GPU scaling)
require two GPUs. CPU-only development (schema validation, CLI, unit
tests) requires no GPU at all.

## Installation

```bash
git clone <repo-url>
cd physical-ai-benchmarks
pip install -e ".[dev]"            # CLI, schemas, tests — no GPU needed
pip install -e ".[training]"       # HuggingFace-reference stack, needs a GPU
pip install -e ".[serving-vllm]"   # vLLM performance stack, needs a GPU
```

See [docker/README.md](docker/README.md) for the containerized setup
(recommended — the training and serving-vllm dependency sets are
intentionally incompatible in one Python environment, see ADR-0001).

## Quick start

```bash
gpuiq-bench doctor          # verify your environment
gpuiq-bench list-models     # see registered model/serving configs
gpuiq-bench list-tracks     # see benchmark tracks A-P and their status
```

## Benchmark tracks

Sixteen independently executable tracks (A-P), prioritized P0-P2. See
[docs/methodology/](docs/methodology/) for track-by-track design docs as
they're written, and `gpuiq-bench list-tracks` for current implementation
status. As of this writing, no track is fully implemented — v0.1 targets
Tracks A-D (reference correctness, action-chunk normalization, unified
latency/throughput measurement, cache-controlled workloads).

## Metrics

See [docs/methodology/metrics.md](docs/methodology/metrics.md) (to be
written alongside Track C) for full definitions. The flagship metric is
**Effective Robot Capacity per GPU** — never calculated from peak
throughput alone, only from real experiments or explicitly-labeled
trace-driven simulations under stated service objectives.

## Research references

See [research/references.bib](research/references.bib) and
[research/references.yaml](research/references.yaml) for the full
bibliography with per-reference relevance/limitations metadata.

## Track A — serving-correctness results (2026-12-10)

The first completed, non-historical track: the real reference checkpoint
(`openvla-7b-oft-libero-spatial-REFERENCE`), same weights, served through
the official Hugging Face implementation vs. this project's custom vLLM
implementation, on LIBERO-spatial (50 trials/task × 10 tasks, seed 7).

| | Success rate |
|---|---|
| Official HF reference | 56.6% (283/500) |
| Custom vLLM serving | 45.4% (227/500) |

Per
[v0.1's stated acceptance criterion](docs/roadmap.md), an unfavorable
result here is a valid, reportable outcome, not something to route around
— a real, confirmed 11.2-point gap was found, and is reported as such. Full
per-task breakdown, raw per-episode logs, and an explicit "what this
does/doesn't mean" discussion are in
[the results write-up](results/track-a-libero-spatial-correctness-2026-12-10/RESULTS.md).
The companion numerical-fidelity verification (ruling out an architectural
bug via direct single-step comparison) is in
[results/historical/2026-12-run4-oft-vs-vanilla/LIMITATIONS.md](results/historical/2026-12-run4-oft-vs-vanilla/LIMITATIONS.md)'s
2026-12-10 follow-up.

## Historical preliminary results

Four benchmark runs predate this repository (2026-12-04 to 2026-12-07,
conducted on the same hardware). Imported with original raw data and
per-run limitations documentation at
[results/historical/](results/historical/README.md). **None of these are
publication-grade** — read the historical README before citing any of
them.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Security

See [SECURITY.md](SECURITY.md).

## Citation

See [CITATION.cff](CITATION.cff).

## License

Apache License 2.0 — see [LICENSE](LICENSE). Third-party components retain
their own licenses — see [NOTICE](NOTICE).
