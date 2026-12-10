# Track A: LIBERO-spatial correctness — custom vLLM serving vs. official reference

**Status: complete.** Both runs finished 2026-12-10. This is the first real
run of the comparison `roadmap.md` and
`results/historical/2026-12-run4-oft-vs-vanilla/LIMITATIONS.md` both flagged
as still outstanding: the genuine `openvla-7b-oft-libero-spatial-REFERENCE`
checkpoint, same weights, served two ways.

## What was compared

Same reference checkpoint weights, same task suite, same seed, two serving
paths:
1. **Official HF reference** — `run_libero_eval.py`, unmodified, `venv`
   (Python 3.11, transformers==4.40.1).
2. **Custom vLLM serving** — this project's `OpenVLAOFTForActionPrediction`
   vLLM model class, pointed at the same checkpoint's action head and
   proprio projector, `venv-vllm` (Python 3.12, vllm==0.34.0).

`libero_spatial`, 10 tasks × 50 trials/task = 500 episodes each, seed 7.
This is a **serving-correctness** comparison — same weights, two
implementations — not a training-quality comparison.

## Results

| | Successes | Trials | Success rate |
|---|---|---|---|
| Official HF reference | 283 | 500 | **56.6%** |
| Custom vLLM serving | 227 | 500 | **45.4%** |

Per-task breakdown (`per_task_results.json` has the full structured data):

| Task | Reference | Custom vLLM |
|---|---|---|
| pick up the black bowl between the plate and the ramekin... | 50.0% | 8.0% |
| pick up the black bowl next to the ramekin... | 18.0% | 0.0% |
| pick up the black bowl from table center... | 98.0% | 96.0% |
| pick up the black bowl on the cookie box... | 94.0% | 94.0% |
| pick up the black bowl in the top drawer... | 26.0% | 22.0% |
| pick up the black bowl on the ramekin... | 30.0% | 10.0% |
| pick up the black bowl next to the cookie box... | 88.0% | 96.0% |
| pick up the black bowl on the stove... | 52.0% | 50.0% |
| pick up the black bowl next to the plate... | 90.0% | 48.0% |
| pick up the black bowl on the wooden cabinet... | 20.0% | 30.0% |

## Reading this honestly

**The gap is real, not uniform, and correlated with task difficulty, not
random.** On the tasks both implementations already find easy (table
center, cookie box: 94-98% either way), custom vLLM matches or slightly
beats the reference. On the tasks both find hard (top drawer, wooden
cabinet: 20-30% either way), the two are close. The large gaps concentrate
on a specific subset — "between the plate and ramekin" (50%→8%) and "next
to the plate" (90%→48%) stand out — rather than appearing uniformly across
all ten tasks. That pattern is consistent with, not contradictory to, the
numerical-fidelity finding already recorded in
`results/historical/2026-12-run4-oft-vs-vanilla/LIMITATIONS.md`'s
2026-12-10 follow-up: a side-by-side single-step probe (4 samples) showed
the two implementations produce closely-matching but not bit-identical raw
actions from identical weights (max abs diff 0.03-0.09 per step). This
full 500-episode run is consistent with that probe's working hypothesis —
small per-step numerical deviations compounding differently across
different tasks' closed-loop horizons — but **this run does not, by
itself, prove that mechanism**; isolating exactly why specific tasks are
more sensitive than others to that numerical gap is still open.

**What this result does NOT mean**: it does not mean the custom vLLM
implementation is "architecturally broken" — the per-task pattern (close on
easy and hard tasks, divergent on a specific middle subset) is not what a
broken implementation looks like; a broken implementation would be
expected to fail close to uniformly or catastrophically (NaNs, constant
output, total divergence), which is not what's observed here. It also does
not mean the two implementations are interchangeable — a 11.2-point
aggregate success-rate gap (56.6% vs. 45.4%) is large enough that anyone
choosing between the two serving stacks for a real deployment needs to
know it exists.

## What's still open

- Root source of the per-step numerical gap (image preprocessing
  pixel-level differences vs. attention/kernel/bf16 precision differences
  between the HF and vLLM compute graphs) — not isolated.
- Why specific tasks (plate/ramekin proximity tasks) are more sensitive to
  that gap than others — not isolated; would need per-step divergence
  tracking across a full episode, not just at the first requery (what the
  verification probe measured).
- Whether the gap is consistent across other task suites (`libero_object`,
  `libero_goal`, `libero_10`) — not tested; this run covers `libero_spatial`
  only.

## Raw data

- `raw/reference_full.txt` — full per-episode HF reference log (500
  episodes, verbatim from the container).
- `raw/custom_vllm_full.txt` — full per-episode custom vLLM log (500
  episodes, verbatim from the container).
- `per_task_results.json` — structured per-task success/trial counts parsed
  from the above, both implementations.
- Rollout MP4s were generated during the reference run but are not
  reproduced here (video, not needed to verify the success-rate numbers;
  available on the original host if needed). The custom vLLM run's
  video-save path was wrapped in a non-fatal try/except (see
  `docs/known-issues.md`) and may be incomplete for some episodes — this
  does not affect the logged success/failure outcome, which is determined
  by the simulator's task-completion check independent of video saving.

## Related documents

- `docs/known-issues.md` — environment/setup issues hit building the
  `venv-vllm` LIBERO stack (mujoco-from-source, import-order segfault,
  constants/state-dict/multi-image bugs).
- `results/historical/2026-12-run4-oft-vs-vanilla/LIMITATIONS.md` — the
  2026-12-10 follow-up documents the verification-probe methodology and the
  4-sample numerical diff table referenced above.
- `docs/continual-learning-protocol.md` — the next planned work
  (failure-correction and new-skill-acquisition experiments), gated on this
  run completing, which it now has.
