# Limitations — 2026-12-run1 (Fine-tuning & inference capacity benchmark)

**Date:** 2026-12-04
**Profile:** development (not publication-grade)
**Model:** OpenVLA-7B base + LoRA fine-tune, Bridge-subset trained
**Imported:** 2026-12-08, raw files unmodified from source

## What this run measured

Fine-tuning throughput/scaling (1-GPU and 2-GPU DDP), VRAM ceiling, LoRA
checkpoint-save cost, and single-request inference latency (compute-only,
plus a simulated network-RTT injection sweep).

## Known limitations

- **Training scale is small**: LoRA r=32, 787 episodes (15 of 1024 real
  Bridge V2 shards — a wrong-bucket download was discarded first, see
  architecture review), 10-step smoke runs plus one 300-step sustained run.
  Loss values are directionally sane but not evidence of a well-trained
  policy — no task-success evaluation was performed.
- **Single-request inference latency used real images/instructions but zero
  concurrency** — not representative of a loaded multi-tenant server. See
  2026-12-run2-concurrency and 2026-12-run3-vllm-lora for concurrent-load
  measurements.
- **Network-RTT sweep was simulated via client-side `time.sleep()`, not
  real network impairment** (no `tc netem` or real remote client). Treat
  the "effective RTT budget" conclusion as a first-pass estimate, not a
  validated network benchmark — Track K's real impairment testing
  supersedes this when it exists.
- **flash-attn was not used** — `attn_implementation="sdpa"` (PyTorch
  native) was used instead after flash-attn-4's CUTLASS-DSL dependency
  proved broken on this Blackwell hardware generation. Latency numbers are
  therefore not representative of a flash-attention-kernel-optimized
  deployment; this is itself a legitimate finding (immature kernel-library
  support on this hardware generation at the time of this run), not a
  shortcut.
- **No independent trials / no confidence intervals.** Per spec §9's
  publication-grade requirements (≥5 independent trials, confidence
  intervals, controlled thermal/power conditions), this run does not meet
  the bar for a publication-grade latency or throughput claim.
- **vLLM was not used for this run** — see 2026-12-run2/3/4 for vLLM-served
  comparisons.

## Raw data

`train_bench_results.jsonl`, `inference_latency_results.json` +
`inference_latency_events.jsonl` — complete, unmodified, no missing
artifacts.
