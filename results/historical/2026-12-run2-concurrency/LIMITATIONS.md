# Limitations — 2026-12-run2-concurrency (naive-serial concurrency floor)

**Date:** 2026-12-04
**Profile:** development (not publication-grade)
**Model:** OpenVLA-7B base, no LoRA
**Imported:** 2026-12-08, raw files unmodified from source

## What this run measured

A naive, thread-based concurrency sweep (1-32 simultaneous requests)
against one resident model with no request batching — explicitly the
"floor" measurement, not a real serving stack. Also measured LoRA
cold-load vs. warm-swap cost and real client-measured network RTT.

## Known limitations

- **This is a deliberately unrealistic serving pattern** (naive thread
  pool, no batching) — it establishes a floor for comparison, not a
  representative deployment. Throughput peaking at concurrency=1 and
  falling monotonically is expected for this architecture, not a surprising
  finding about the model itself.
- **Concurrency sweep stops at 32**, well below the spec's recommended
  1→256 sweep (spec §9 Track C) — later runs (run3/run4) extend to 256.
- **Sample size per concurrency level is not documented as meeting the
  spec's ≥10,000-completed-request publication-grade target** — treat as a
  development-profile result.
- **No GPU telemetry (utilization/power/temp) was correlated with this
  run** — Track F/telemetry work was not yet built at the time.
- **Single GPU, single adapter pair** — not a multi-GPU or large-adapter-count
  result; see Track H/P for that scope.

## Raw data

`concurrency_results.json` + `concurrency_events.jsonl` — complete,
unmodified, no missing artifacts.
