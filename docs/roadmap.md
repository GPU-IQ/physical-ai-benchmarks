# Roadmap

## v0.1 — Scientific baseline (current target)

Tracks A-D, core harness, common model/serving interface, experiment
schemas, CLI foundation, research registry, historical-results import,
automated tests.

**Acceptance criteria**: custom OFT-style implementation's correctness has
been evaluated against the real reference checkpoint; actual action-chunk
dimensions established empirically; equivalent per-request latency
measurement operational; cache behavior controlled/documented; reproducible
comparison configs exist; raw results and manifests retained; historical
limitations preserved. **If correctness fails, performance claims are
blocked until resolved — a failure here is a valid, reportable v0.1
outcome, not something to route around.**

**Status as of 2026-12-09**: repo skeleton, schemas, CLI foundation,
model-adapter interface, research registry, and historical-results import
are done. Tracks A-D themselves (the actual benchmark logic) are not yet
implemented. The real OpenVLA-OFT reference checkpoint has been downloaded.
The proprio-projector gap is now closed on BOTH the training side (real
`ProprioProjector`, verified checkpoint shapes, real 10-step run with
descending loss / zero NaNs) and the serving side (`openvla_oft_vllm.py`
loads and forwards the trained proprio projector through a new vLLM
multimodal modality, verified against the real 7B model with a real
proprio-sensitivity check) — see
`results/historical/2026-12-run4-oft-vs-vanilla/LIMITATIONS.md`'s
2026-12-08/09 follow-up for full detail. Still open before Track A's
correctness comparison can run for real: the actual comparison against the
genuine reference checkpoint on LIBERO-spatial inputs (not Bridge) — the
implementation can now express the real model's proprio pathway, but no
task-performance validation against the reference has been run yet.

## v0.2 — GPU performance engineering

Tracks E-G. A scientifically supported negative result (no improvement
found) is an acceptable outcome, not a failure to ship.

## v0.3 — Multi-tenant inference

Tracks H, N, O.

## v0.4 — Robot fleet benchmarking

Tracks I, J.

## v0.5 — Distributed edge benchmarking

Tracks K, L, M, P.

## v1.0 — Physical AI Benchmark Suite

Stable CLI, versioned schemas, complete methodology docs, reproducible
reference configs, validated reports, automated tests, public contribution
framework, security/licensing review complete, documented limitations,
independent reproducibility instructions.

See the full engineering spec (held outside this repo as the originating
design document) for complete per-release acceptance criteria.
