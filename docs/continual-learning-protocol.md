# Continual-learning loop protocol: failure-correction and new-skill acquisition

**Status: spec only, not yet executed.** This document exists to fix the
exact methodology — every demo count, round count, and metric formula below
is pinned to a cited source — *before* any fine-tuning code runs, per this
project's "no fabrication, verifiable credibility" requirement. If the
implementation ever deviates from this spec, the deviation must be recorded
here and justified, not silently absorbed into results.

This protocol does not map onto the lettered Tracks A-P referenced in
`roadmap.md` (that scheme comes from an external engineering spec this repo
doesn't hold) — it's recorded here as its own named protocol instead of
being forced into an unverified track label.

## Why this exists

Track A's correctness run answers "does the custom serving implementation
reproduce the reference checkpoint's behavior." This protocol answers two
different, equally real questions an engineer running a production robot
line would ask:

1. **Failure correction**: the robot is underperforming on a specific task.
   How long does it take, on this hardware, to detect that, retrain, and
   verifiably fix it — without breaking other tasks?
2. **New-skill acquisition**: the production line changes and the robot
   needs a skill it's never had. How long does it take to get it working at
   an acceptable rate, on this hardware, from a small number of
   demonstrations?

Both are reported as **wall-clock time per cycle**, because that's the
number that actually matters for a line that can't tolerate long human
intervention — and because training/inference throughput on this hardware
(the GPU performance work already discussed) is exactly what determines
that wall-clock time.

## Scenario 1 — Failure-correction loop

**Grounded in**: DAgger (Ross, Gordon & Bagnell, 2011, arXiv:1011.0686) —
the foundational "deploy, observe failures, get corrective labels, retrain"
cycle. DAgger's own analysis doesn't mandate a universal iteration count;
a recent robot-manipulation ablation (DreamVLA, humanoid tasks, arXiv:2611.10872)
used **k=3** correction rounds and showed the gain was attributable to the
correction process itself (a matched same-data-volume control without
correction stayed flat). **3 rounds** is adopted here on that precedent —
not an arbitrary choice, but also not claimed as a universal optimum.

**Critical adaptation, stated explicitly**: DAgger's "expert corrects the
failure states" step assumes a live expert. We have no live expert — so the
corrective signal for a round is **additional real LIBERO expert
demonstrations for the task(s) with the lowest measured success rate**,
drawn from LIBERO's existing teleoperated demo dataset, not the policy's
own failed rollouts (training on the policy's own failures would reinforce
the mistake, not correct it — see prior discussion in this conversation).

**Procedure**:
1. **Round 0 (baseline)**: the custom-vLLM Track A full run currently in
   progress (`libero_spatial`, 50 trials/task × 10 tasks, same reference
   checkpoint weights) *is* round 0 — no extra run needed once it finishes.
   Identify the task(s) with the lowest success rate from its real,
   already-logged per-task results.
2. **Rounds 1-3**: for each round,
   - Pull the full 50-demo teleoperated demo set LIBERO already ships for
     the lowest-success task(s) from `libero_spatial_no_noops` (already
     downloaded, 1.8GB, confirmed present at
     `/workspace/data/libero_spatial_no_noops/1.0.0`).
   - Fine-tune via `train_bench_oft.py` (existing script) starting from the
     reference checkpoint's weights, LoRA + action head + proprio projector,
     with this task's demos added to the training mix.
   - Re-run the **entire 10-task suite** (not just the corrected task) —
     this is both the correction check and the forgetting check in one eval.
   - Record: per-task success rate before/after, wall-clock fine-tune time,
     wall-clock eval time.
3. Report a table: round × task × success rate, plus total wall-clock time
   per round (fine-tune + eval), so the "time to correct a failure" number
   is a real measurement, not an estimate.

**What this does NOT claim**: this is not a live, human-in-the-loop DAgger
deployment — no new expert labels are collected at runtime, since
LIBERO's held-out task demos substitute for them. That substitution is the
whole reason this protocol is reproducible without a human in the loop, and
it is stated here so nobody mistakes the round-over-round numbers for live
DAgger.

## Scenario 2 — New-skill acquisition ("line change")

**Grounded in**: LOTUS (Wan et al., 2023, arXiv:2311.02058), a continual
imitation-learning method built directly on LIBERO, which establishes the
convention adopted here: base tasks get **N=50** demonstrations (the
convention this project already uses for `libero_spatial`), and each
*newly introduced* task in the lifelong-learning stage gets **N=10**
demonstrations — deliberately small, simulating "we don't have a full demo
set for the new product yet, just enough to start." This is not invented
here; it's LIBERO's own community-adopted convention for this exact
scenario. Separately, the OpenVLA paper (arXiv:2406.09246) and later
LoRA-adaptation work report **10-150 demos** as the practical range for
adapting an existing checkpoint to a new task — 10 sits at the
low/fast end of that established range, consistent with "line changed,
need something working fast."

**Held-out task**: `libero_object` (a different task suite from
`libero_spatial`, which the reference checkpoint was fine-tuned for) — a
different suite of objects/manipulations represents "new product on the
line" more honestly than holding out one task within the same suite, where
the objects (bowl, plate, ramekin) and spatial-reasoning skill largely
repeat. Specific task to be confirmed once its demo data is downloaded (see
prerequisite below) — default to `libero_object` task_id 0 unless its demo
data is unusable for some reason, in which case this doc will record why a
different task was substituted.

**Metrics** (citing the ambiguity honestly, not picking a formula that
looks cleaner than what the field actually agrees on): LIBERO's continual-
learning papers report **Forward Transfer (FWT)** and **Negative Backward
Transfer (NBT)**, but published definitions of FWT are not fully consistent
across papers (confirmed via direct comparison of VLA-OS, arXiv:2506.17561,
vs. RIFAR, arXiv:2610.03079, vs. MTIL, arXiv:2505.12410 during the research
for this doc). Strict FWT (performance vs. training the new task from
scratch) requires a from-scratch training run on `libero_object` as a
baseline — out of scope for this hardware/timeline and **not claimed
here**. What is reported instead, explicitly labeled as a simplified
stand-in and not as formal FWT:
- **New-task success rate after fine-tuning** (50-trial eval on the new
  task, same convention as every other eval in this project) — the direct,
  honest answer to "did it learn the new skill."
- **NBT (forgetting check)**: re-run the original `libero_spatial` 10-task
  suite before vs. after the new-skill fine-tune, using the task-wise
  NBT formula from arXiv:2611.31903 (average success-rate drop across the
  task boundary, negative values permitted when performance improves) —
  this one does have a concrete, citable formula, unlike FWT.

**Procedure**:
1. **Prerequisite, not yet done**: download LIBERO's actual teleoperated
   demonstration dataset for `libero_object` (only the bddl/init-state
   config files are present on the box right now — confirmed via a direct
   filesystem check, 2026-12-10 — the raw demos themselves are not). This
   is a real, open step, recorded here rather than silently assumed.
2. Fine-tune from the `libero_spatial`-reference checkpoint's weights
   (not from base OpenVLA-OFT) — this is the realistic framing: an
   existing production model gaining an additional skill, not training
   from nothing.
3. Evaluate: new-task success rate (50 trials), then re-run the original
   `libero_spatial` suite (50 trials/task × 10 tasks) for the NBT check.
4. Record wall-clock time for the whole cycle (fine-tune + both evals) as
   the "new-skill acquisition time" headline number.

## Scheduling

Neither experiment starts until both of Track A's currently-running
500-episode evals (reference HF, GPU 0; custom vLLM, GPU 1) finish — new
fine-tuning/eval work competing for the same two GPUs risks corrupting the
in-progress, not-yet-reproducible Track A data. Status as of this doc's
creation (2026-12-10, ~19:50): reference run 234/500 episodes, custom vLLM
run 98/500 episodes.

## Credibility checklist for execution

- Every fine-tuning run's exact command, hyperparameters, and dataset
  composition recorded verbatim (not summarized from memory afterward).
- Raw per-episode eval logs preserved for every round of both experiments,
  success or failure, per this project's existing engineering principle.
- No number in the final write-up without either a direct citation (for
  methodology/convention) or a pointer to the raw log file that produced
  it (for a measured result).
- If `libero_object` demo data turns out to be unusable or the download
  fails, that failure is reported here, not routed around silently.
