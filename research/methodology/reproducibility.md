# Reproducibility methodology

## Serving-engine commit tracking

`software.serving_engine.commit` in the experiment manifest (see
`results/schemas/experiment-manifest.schema.json`) must be a real git commit
hash when the engine was built from source, and explicitly `null` with
`source: "pypi-release"` (or `"conda-release"`) when it was not. **Never
fabricate a commit hash for a release install.** This project's existing
vLLM install (0.34.0) is a pip release with no corresponding commit — that
is a legitimate, honestly-documented state, not a gap to paper over.

## GPU/hardware identification

Record GPU UUIDs (via `nvidia-smi --query-gpu=uuid`) or, if a sanitized
public release requires it, a stable anonymized identifier mapped
internally to the real UUID — never the literal hostname or internal IP of
infrastructure that hasn't been authorized for public disclosure (spec
§15; do not name "Charter" or disclose infrastructure-specific
configuration in public artifacts until authorized).

## Container capability requirements

Some tooling (Nsight Compute) requires `--cap-add=SYS_ADMIN` on the
container, confirmed 2026-12-08 — see `docker/README.md`. Record whether a
run's container had this capability in the manifest's `software` block if
profiling data is attached to that run.

## What "reference checkpoint" means

A model config's `is_reference_checkpoint: true` (see
`configs/models/*.yaml`) means it is the genuine published checkpoint from
the paper/organization that originated the architecture — not a
locally-trained reproduction, however architecturally faithful. See
`results/historical/2026-12-run4/LIMITATIONS.md` for a concrete example of
why this distinction matters: an architecturally-faithful but
differently-trained model can look superficially similar while being
numerically and behaviorally unrelated to the real reference.
