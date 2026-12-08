# Changelog

All notable changes to this project are documented here. Format loosely
follows [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added

- Initial repository scaffold: package layout (`src/gpuiq_bench/`), CLI
  foundation (`doctor`, `list-models`, `list-tracks`, `validate`; `run`,
  `profile`, `fleet`, `network`, `compare`, `report`, `verify`, `dashboard`
  registered as explicit not-yet-implemented stubs), experiment-manifest
  JSON Schema (v0.1.0), common model-adapter interface, research registry
  (`research/references.bib` + `research/references.yaml`), two Dockerfiles
  (training + vLLM-serving per ADR-0001), CI/security-scanning workflow
  skeletons, core documentation (README, CLAUDE.md, CONTRIBUTING, SECURITY,
  this CHANGELOG, CITATION.cff).
- Imported four historical preliminary benchmark runs (2026-12-04 to
  2026-12-07) with original raw data and per-run `LIMITATIONS.md`, including
  a title/scope correction for the "OFT vs. vanilla" run (it does not use
  the real published OpenVLA-OFT checkpoint).
- Downloaded the real `moojink/openvla-7b-oft-finetuned-libero-spatial`
  reference checkpoint for future Track A correctness validation.
- Installed and verified Nsight Compute kernel-level profiling on the
  Charter development box (required adding `--cap-add=SYS_ADMIN` to the
  benchmark container, not a host-wide driver change).

### Known gaps as of this scaffold

- Tracks A-P are not yet implemented (registry/interfaces only).
- The custom OFT-style vLLM implementation has no proprioceptive-state
  input/projector, a prerequisite gap for a meaningful Track A correctness
  comparison against the real reference checkpoint.
- No GitHub repository has been created publicly; this repository is local
  only pending explicit authorization to publish.
