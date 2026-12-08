# Limitations — 2026-12-run3-vllm-lora (real vLLM multi-LoRA fleet serving)

**Date:** 2026-12-06
**Profile:** development (not publication-grade)
**Model:** OpenVLA-7B base + 2 synthetic-purpose LoRA adapters (decoder-only
target modules, 10 training steps each on the same Bridge subset as run1)
**Imported:** 2026-12-08, raw files unmodified from source

## What this run measured

Real vLLM multi-LoRA batched serving (vLLM's native scheduler, Punica
kernel) vs. the run2 naive-serial floor, concurrency 1→256, 3 rounds per
level, real Bridge-sourced images/instructions.

## Known limitations

- **Both LoRA adapters are synthetic-purpose** — trained for 10 steps each,
  not representative of a production-quality fine-tuned robot policy. They
  exist to exercise the multi-adapter *serving mechanics* (routing,
  batching, correctness of per-adapter output), not to demonstrate any
  particular robot-task capability. Do not describe these as "2 robot
  models" in any public-facing summary without this qualifier.
- **Only 2 adapters tested** — spec Track H's full sweep (1/2/4/8/16/32)
  has not been run. Adapter-count scaling beyond 2 is unmeasured.
- **The "41x throughput / 65x lower p50" headline comparison is against
  run2's deliberately unrealistic naive-serial floor**, not against any
  other production serving stack (TensorRT-LLM, SGLang, etc.) — it
  demonstrates that batched multi-tenant serving beats no-batching serving,
  which is expected, not a competitive claim against other real serving
  engines.
- **No independent trials in the publication-grade sense** — 3 rounds per
  concurrency level pools samples for percentile stability, but does not
  meet spec §9's ≥5-independent-trial / confidence-interval bar.
- **No GPU telemetry correlated with this run.**
- **Single GPU.**

## A real bug that was caught and fixed before trusting this data

`LLM()` defaults `disable_log_stats=True`, which left `RequestOutput.metrics`
as `None` — the first sweep attempt silently reported identical wall-clock
time as every percentile. Fixed with `disable_log_stats=False` and by using
monotonic-clock `last_token_ts - queued_ts` for per-request latency
(mixing wall-clock `arrival_time` with monotonic `queued_ts`/`last_token_ts`
would have produced nonsense). This is recorded here because it is exactly
the kind of silent-corruption bug the spec's "do not fabricate or silently
replace measured data" principle exists to catch — anyone reproducing this
benchmark with vLLM's offline API should know to check for it.

## Raw data

`vllm_concurrency_results.json` + `vllm_concurrency_events.jsonl` —
complete, unmodified, no missing artifacts.
