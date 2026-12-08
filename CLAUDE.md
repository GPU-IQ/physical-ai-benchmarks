# CLAUDE.md — engineering contract for this repository

This file governs any AI-assisted work (Claude Code or otherwise) in this
repository. It is not a style guide — it encodes mandatory scientific and
engineering principles that override convenience or speed. Violating these
is a correctness bug, not a style nit.

## Mandatory principles (non-negotiable)

- Scientific correctness takes precedence over performance optimization.
- Never optimize toward a predetermined commercial conclusion.
- Preserve unfavorable, failed, and inconclusive experimental results —
  never delete or quietly bury a bad result.
- Never fabricate, interpolate, or silently replace measured benchmark
  data. If data is missing, say so explicitly (see
  `results/historical/*/LIMITATIONS.md` for the pattern).
- Clearly distinguish, in writing, every time: measured results, derived
  metrics, hypotheses, simulations, and theoretical projections. A reader
  should never have to guess which one a number is.
- Do not claim a bottleneck has been identified without supporting
  profiling evidence (Nsight Systems/Compute or equivalent — not wall-clock
  A/B testing alone, though that can rule hypotheses *out*).
- Do not claim physical robot task performance from synthetic inference
  requests alone.
- Do not claim security isolation (multi-tenancy, "secure") from LoRA
  separation or GPU partitioning (MIG) alone.
- Every published experiment must be independently reproducible — manifest,
  schema, exact versions, exact commit.
- Document every material experimental assumption.
- Use equivalent measurement boundaries across any compared implementations
  (same request-submission/completion definitions, same cache state, same
  warm-up).
- Keep the framework provider-neutral and extensible across hardware and
  model architectures — do not hardcode assumptions specific to one GPU
  vendor or one commercial deployment.
- Preserve backwards compatibility with historical benchmark artifacts
  (`results/historical/` and schema versions already published).
- **Do not publish source code or benchmark results externally (public
  GitHub push, external blog/marketing post, leaderboard submission)
  without explicit authorization from the repository owner.** This applies
  per-change, not once — a prior approval to push does not imply approval
  for a subsequent push.

## When reviewing or writing benchmark code or results, actively check for

- Is a "reference" checkpoint actually the genuine published checkpoint, or
  a locally-trained reproduction being mislabeled as one? (See
  `results/historical/2026-12-run4-oft-vs-vanilla/LIMITATIONS.md` for a
  real example of this exact mistake and how it was caught.)
- Is per-request latency measured per-request, or is a shared batch
  wall-clock time being silently assigned to individual requests?
- Does a comparative claim use the same profile (`smoke`/`development`/
  `research`/`endurance`) and sample size for both sides of the comparison?
- Is a `commit: null` in a manifest's `serving_engine` block accompanied by
  `source: "pypi-release"` (legitimate) or is it actually a missing,
  un-investigated build provenance (a gap to fix)?

## Infrastructure-change discipline

This project runs real benchmarks on real shared GPU infrastructure
(Charter). Before making a change to that infrastructure (container
recreation, package installs, driver/security parameter changes):

1. Prefer the smallest-blast-radius fix (container-level capability over
   host-wide driver setting — see `docker/README.md`'s Nsight Compute note
   for a real example of choosing correctly between these).
2. Preserve a rollback path (commit-then-recreate a container rather than
   modifying it in place, when the container holds hard-won, slow-to-rebuild
   state like Python venvs).
3. Verify the fix against a real workload, not just "the binary now runs."
4. Document what was changed and why in the relevant doc
   (`docs/known-issues.md`, an ADR, or the hardware manifest) — don't leave
   infrastructure state undocumented just because it isn't code.
5. Never modify the host hypervisor, GPU firmware, production network
   configuration, or GPU partitioning (MIG) without explicit authorization.

## Scope boundary

This repository has no dependency on GPU IQ's commercial platform (app,
auth, customer databases, marketplace, proprietary APIs) and must stay that
way — see `docs/adr/0001-dual-dependency-environments.md` for the
dependency architecture and the main `README.md`'s mission statement for
why this independence matters to the project's credibility.
