# Historical preliminary results (2026-12-04 to 2026-12-07)

Four benchmark runs conducted before this repository existed, on the same
Charter GPU hardware this project continues to use. Imported 2026-12-08
with raw data unmodified and a per-run `LIMITATIONS.md`.

**None of these four runs are publication-grade** (spec §9: profile =
development throughout, no ≥5-independent-trial statistics, no confidence
intervals). They are preserved as historical input data and as the origin
of several real findings this project's roadmap is built around — not as
validated reference benchmarks.

| Run | Date | What it measured | Read this first |
|---|---|---|---|
| [2026-12-run1](2026-12-run1/LIMITATIONS.md) | 12-04 | Fine-tuning throughput/scaling, VRAM ceiling, single-request inference latency | Simulated (not real) network RTT sweep |
| [2026-12-run2-concurrency](2026-12-run2-concurrency/LIMITATIONS.md) | 12-04 | Naive-serial concurrency floor (1-32), adapter swap cost | Deliberately unrealistic serving pattern — a floor, not a deployment |
| [2026-12-run3-vllm-lora](2026-12-run3-vllm-lora/LIMITATIONS.md) | 12-06 | Real vLLM multi-LoRA serving vs. the floor, 1-256 concurrency | Only 2 synthetic-purpose adapters tested |
| [2026-12-run4-oft-vs-vanilla](2026-12-run4-oft-vs-vanilla/LIMITATIONS.md) | 12-07 | OFT-style vs. vanilla serving, latency-vs-throughput tradeoff | **Read this one's title-correction section before citing it anywhere** — "OFT" here is not the real published OpenVLA-OFT model |

See `docs/methodology/reproducibility.md` for what "reference checkpoint"
means and why that distinction matters, and
`research/hypotheses/oft-serving-latency-vs-throughput.md` for the open
hypothesis run4 raised that Track F is meant to confirm or refute with real
kernel-level profiling.
