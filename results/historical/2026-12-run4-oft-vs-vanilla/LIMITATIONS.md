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

## Follow-up (2026-12-08/09) — proprio-projector gap: CLOSED (training + serving)

The "missing proprioceptive-state input / proprio projector" gap identified
above is now closed on both the training and serving sides.

**Training side (2026-12-08)**:
- `train_bench_oft.py` (Charter box) now instantiates a real `ProprioProjector`
  (vendored verbatim from `moojink/openvla-oft`'s `prismatic/models/projectors.py`,
  fetched directly from GitHub, not reconstructed from memory), trains it
  alongside the LoRA adapter and action head, and saves it as
  `proprio_projector--latest.pt`.
- Verified with a real 10-step run on `bridge_orig`: descending loss, zero
  NaNs, and the saved checkpoint's `fc1`/`fc2` shapes match the real
  reference checkpoint's `proprio_projector--150000_checkpoint.pt` exactly
  (`(4096, 8)` / `(4096, 4096)`).
- Caught and fixed a real bug in the process: the vendored constants file
  hardcoded `PROPRIO_DIM = 7`, which crashed on first real use
  (`mat1 and mat2 shapes cannot be multiplied (2x8 and 7x4096)`). The actual
  OXE-standardized `bridge_orig` proprio state is 8-dim (`StateEncoding.POS_EULER`:
  6D EEF pose + 1 pad + 1 gripper), confirmed via
  `OXE_DATASET_CONFIGS["bridge_orig"]["state_encoding"]`, not 7. Corrected to 8.

**Serving side (2026-12-09)**: `openvla_oft_vllm.py`/`OpenVLAOFTForActionPrediction`
(the actual model class this run's `vllm_concurrency_oft_*` numbers came
from) now loads the trained proprio projector and forwards it. Proprio
required its own new vLLM multimodal modality (a custom
`MultiModalDataParser` subparser + a `get_passthrough_data()`-based
`ModalityDataItems` subclass, bypassing the HF processor entirely, plus a
second `PromptInsertion` under its own modality name sharing the image
insertion's `PromptIndexTargets.prefix([bos_token_id])` target) — this
composition was de-risked with two standalone toy prototypes
(`toy_proprio_multimodal.py`, `toy_proprio_multimodal2.py`) before being
added to the production class, following this project's established
discipline of proving risky vLLM-internals patterns in isolation first (the
same approach `toy_steppool_model.py` used for the pooling pattern). Several
real implementation bugs were caught and fixed along the way (a literal-
token-match target breaks vLLM's automatic dummy-profiling pass; wrapping a
multi-image batch's combined embedding tensor in a single list entry breaks
vLLM's implicit per-item auto-splitting; the vision backbone's output is a
3D `(num_images, num_patches, hidden)` tensor, not a pre-flattened 2D one).

Verified against the REAL 7B model, not a toy (`verify_oft_vllm.py`,
`verify_oft_proprio_ablation.py`): base model and LoRA-applied passes both
produce real `(5, 7)` action chunks with real images, no NaNs; the real
trained LoRA genuinely changes the output vs base (max abs diff 4.72); and
critically, two very different real proprio vectors on the same
image+instruction+LoRA produce genuinely different outputs (max abs diff
0.27) — confirming proprio is real signal reaching the model, not silently
dropped by a masking/shape bug. `DEFAULT_ACTION_HEAD_PATH` was also updated
to point at the new proprio-trained checkpoint set
(`bench-lora-oft-proprio-out-w1-b8`), since an action head trained without
proprio input would otherwise be fed hidden states from a model that now
also attends to a proprio token — a real distribution mismatch, not just a
stale default.

**What is still NOT closed**: this remains NOT a reproduction of the
published OpenVLA-OFT model (see "Title correction" above) — the gap closed
here is architectural/plumbing completeness (the custom implementation can
now express the real model's proprio pathway at all), not task-performance
validation. Track A's real correctness comparison (against the genuine
`openvla-7b-oft-libero-spatial-REFERENCE` checkpoint on LIBERO-spatial
inputs) has now been run — see the 2026-12-10 follow-up below. This run's
own serving numbers above were
produced without proprio and remain accurately described as such — they
have not been re-measured with the now-closed proprio pathway.

## Follow-up (2026-12-10) — Track A real correctness run, COMPLETE

**Final result**: official HF reference 283/500 (56.6%) vs. custom vLLM
serving 227/500 (45.4%) — a real, confirmed 11.2-point aggregate gap, full
per-task breakdown and raw per-episode logs in
`results/track-a-libero-spatial-correctness-2026-12-10/RESULTS.md`. The
per-task pattern (close on the easiest and hardest tasks, divergent on a
specific middle subset) is consistent with, but does not by itself prove,
the numerical-compounding hypothesis below — see that file's "Reading this
honestly" and "What's still open" sections before citing this number
anywhere.

Track A's real correctness comparison ran for the first time:
the genuine `openvla-7b-oft-libero-spatial-REFERENCE` checkpoint, same
weights, evaluated on LIBERO-spatial (50 trials/task × 10 tasks, seed 7)
through two serving paths in parallel on separate GPUs — (1) the official
HF reference implementation (`run_libero_eval.py`, unmodified) and (2) this
project's custom vLLM `OpenVLAOFTForActionPrediction` class, pointed at the
reference checkpoint's own `action_head--150000_checkpoint.pt`/
`proprio_projector--150000_checkpoint.pt` (not this project's own
Bridge-trained LoRA — see "Title correction" above for why that would be
meaningless here). This is a **serving-correctness** comparison: same
weights, two implementations, not a training-quality comparison.

Both 500-episode runs have completed; final success rates are above, with
the raw per-episode logs preserved in
`results/track-a-libero-spatial-correctness-2026-12-10/raw/`.

**Mid-run finding (not yet final, but independently verified, not
speculation):** at the same point in both runs (task 0, 50/50 episodes
each), the official reference implementation scored 50% (25/50) and the
custom vLLM implementation scored ~6% (3/49) — a large, real gap, not
task-difficulty noise. Before accepting or explaining this gap, it was
checked directly rather than assumed:

A side-by-side single-step probe (`probe_reference_capture.py` /
`probe_custom_vllm.py`, GPU 0, run alongside the live evals without
touching either) captured 4 identical real observations (task 0, episode
indices 0-3, after the same `num_steps_wait` dummy actions both control
loops use) and fed each through both implementations independently,
comparing raw unnormalized action-chunk output:

| Episode | Max abs diff | Mean abs diff |
|---|---|---|
| 0 | 0.0436 | 0.0039 |
| 1 | 0.0765 | 0.0060 |
| 2 | 0.0888 | 0.0052 |
| 3 | 0.0330 | 0.0031 |

This rules out an architectural/correctness bug: the two implementations
produce closely matching single-step predictions from identical weights —
no NaNs, no sign flips, no wild divergence, consistent magnitude across 4
independent samples. The serving implementation (chunk-length constants,
`module.`-prefix state-dict loading, multi-image handling, prompt
construction, unnormalization) was already separately verified correct via
this same probe process before the full run was launched.

**Working hypothesis, not yet confirmed down to root cause:** LIBERO-spatial
is a long-horizon closed-loop task (~220 steps/episode, ~27 requery cycles
via 8-step open-loop action chunks). A few-centimeter-scale per-step
deviation — the kind this probe measured, and which would be negligible for
most model-serving correctness checks — can compound across dozens of
control steps in a precision-sensitive manipulation task and flip episodes
from success to failure. This has **not** been confirmed by actually
tracking per-step divergence growth across a full episode (only verified at
the first requery of each episode so far), and the source of the residual
numerical gap itself — image preprocessing (pixel-level differences) vs.
attention/kernel precision (different attention backend or bf16 rounding
path between the HF and vLLM compute graphs) — has not been isolated.
Anyone treating this as settled without reading this paragraph is
over-claiming.
