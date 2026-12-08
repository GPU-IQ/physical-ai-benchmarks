# Limitations — 2026-12-run4-oft-vs-vanilla (OFT-architecture vs. vanilla serving tradeoff)

**Date:** 2026-12-07
**Profile:** development (not publication-grade)
**Imported:** 2026-12-08, raw result/event files unmodified from source; one
piece of supporting evidence (the action-head stub-vs-real profiling pass)
could not be located as a raw artifact — see below.

## Title correction — read this first

This run is informally called "OpenVLA-OFT vs. vanilla OpenVLA" in prior
session notes and in the GPU IQ marketing site. **That name overstates what
was actually benchmarked.** The "OFT" model in this run is:

- Vanilla OpenVLA-7B's own pretrained base weights (`config.json` is
  byte-identical to the vanilla checkpoint's — confirmed by diff, 2026-12-08),
  **not** the real published OpenVLA-OFT checkpoint, which has a distinct
  pretraining recipe (parallel decoding, continuous action representation
  baked in during pretraining).
- Wrapped in OFT-style *serving* code (StepPool token pooling, external
  `L1RegressionActionHead`).
- Fine-tuned with a from-scratch LoRA adapter + action head trained for only
  10 steps on an unrelated 787-episode Bridge subset.
- **Missing a proprioceptive-state input / proprio projector entirely** —
  confirmed 2026-12-08 by downloading the real reference checkpoint
  (`moojink/openvla-7b-oft-finetuned-libero-spatial`, now at
  `configs/models/openvla-oft-hf-reference.yaml`), which ships a
  `proprio_projector--150000_checkpoint.pt` this implementation never built.

**Correct description: this run compares vanilla OpenVLA-7B's autoregressive
serving pattern against an OFT-style parallel-decode serving pattern applied
to the same base weights.** It is a legitimate and useful *serving-pattern*
comparison (latency-vs-throughput tradeoff under vLLM), but it is **not**
evidence about the real published OpenVLA-OFT model's task performance,
action quality, or numerical behavior. Track A's correctness validation,
when it runs, must use the real reference checkpoint and LIBERO-spatial
inputs, not this run's Bridge-trained artifact.

## What this run actually measured (accurately described)

Real vLLM-served concurrency sweep (1→256, 3 rounds/level, real Bridge
images) comparing:
1. Vanilla OpenVLA-7B autoregressive decode (same model as run2/run3).
2. The custom OFT-style-serving model described above.

Headline result: OFT-style serving wins decisively on single-request
latency (24.0ms vs. 87.4ms p50 at concurrency=1, ~3.6x) but loses
decisively on fleet-throughput ceiling under load (~62-67 req/s plateau vs.
vanilla's ~180-200 req/s; at matched concurrency=32, vanilla is ~2.1x
higher throughput and lower latency on both p50 and p95). This is a
genuine latency-vs-throughput tradeoff, not a one-sided win, and should
never be flattened to "OFT is faster" in any summary.

## Root-cause investigation

The action-head-batching hypothesis (unbatched Python-loop head causing the
throughput ceiling) was tested via a real stub-vs-real A/B: a
`OFT_HEAD_MODE=stub` mode bypassing the regression head entirely vs. the
real head, at fixed concurrency=64, 5 rounds each. Result: real head
compute measured at ~0.36ms/call (~2.4% of round time); stub and real modes
were statistically indistinguishable in total wall-clock. **This rules out
the action-head as the bottleneck.** The remaining hypothesis — that every
OFT-style request is a long, compute-bound single forward pass that doesn't
benefit from vLLM's continuous-batching-friendly short decode steps the way
vanilla's autoregressive loop does — is **directionally supported by this
wall-clock evidence but has not been confirmed with Nsight Compute
kernel-level profiling** (SM utilization, kernel launch overhead). Nsight
Compute is now installed and verified working (2026-12-08, see
`physical-ai-benchmarks-hardware-manifest.json`) — Track F should run this
confirmation for real before the prefill-bound explanation is presented as
settled.

## Missing raw artifact

The stub-vs-real head profiling pass's raw numeric output (per-call timing
log) was not found as a saved file anywhere on the Charter box during the
2026-12-08 import — only the summary conclusion survived in prior session
notes. Per spec §3's "if raw data cannot be located, preserve the available
summary and explicitly identify the missing artifact" requirement: **the
summary above is preserved; the raw per-call timing log for this specific
A/B is not available and should be treated as unverifiable until the A/B is
re-run** (the script that produced it, `profile_oft_bottleneck.py`, still
exists and can be re-run to regenerate real raw data).

## Other known limitations

- Single OFT adapter exists for this thread — no multi-adapter OFT
  comparison.
- No independent trials in the publication-grade sense (3 rounds/level, not
  ≥5 with confidence intervals per spec §9).
- Single GPU.
- Pooling-model requests (`.encode()`) have no per-request streaming
  concept — the shared per-batch wall-clock time used for OFT's latency is
  the *correct* measurement for this serving mode, not an approximation
  (confirmed when this run was first built: `PoolingRequestOutput` has no
  `.metrics` attribute at all, unlike `generate()`'s `RequestOutput`).

## Raw data

`vllm_concurrency_oft_results.json` + `vllm_concurrency_oft_events.jsonl` —
complete, unmodified, no missing artifacts (these two files; see above for
the one separately-missing profiling artifact).
