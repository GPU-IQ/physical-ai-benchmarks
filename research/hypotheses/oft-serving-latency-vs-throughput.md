# Hypothesis: OpenVLA-OFT's serving pattern trades fleet throughput for single-request latency

**Status:** directionally supported by wall-clock A/B evidence; NOT YET confirmed by kernel-level (Nsight Compute) profiling.
**Originating observation:** 2026-12-07 benchmark session (see `results/historical/2026-12-run4/`).

## Hypothesis

OFT-style parallel single-forward-pass decode gives a large single-request
latency win over vanilla OpenVLA's autoregressive decode loop, but a worse
fleet-throughput ceiling under concurrent load, because:

1. Every OFT request is a long, compute-bound prefill-style forward pass
   over the full prompt + action-marker-token sequence, with no cheap,
   highly-batchable incremental decode steps for vLLM's continuous batching
   to exploit.
2. (Ruled out 2026-12-07 via a real stub-vs-real head A/B — see the
   historical run's limitations doc — this was NOT the cause): the
   per-request Python-loop action-head execution.

## What would confirm or refute this

Nsight Compute kernel traces (now installed and verified working as of
2026-12-08, see `physical-ai-benchmarks-hardware-manifest.json`) comparing
SM utilization, kernel launch overhead, and batching efficiency between the
vanilla autoregressive decode kernels and the OFT single-pass forward
kernels, under matched concurrency. Track F.

## Relationship to published research

Motivated by, but not validated by, Sarathi-Serve's (Agrawal et al. 2024)
and DistServe's (Zhong et al. 2024) prefill/decode execution-characteristic
framing — see `research/references.yaml`. Those papers describe general
LLM serving dynamics; this hypothesis is about this project's own OFT
implementation on this project's own hardware and must be confirmed with
this project's own profiling, not assumed from the general literature.

## Do not cite this hypothesis as a confirmed finding until Track F runs.
