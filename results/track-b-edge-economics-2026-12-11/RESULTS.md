# Track B: edge GPU economics (VLA/robotics workload)

Companion to the same two benchmarks run against a second, non-robotics
workload (industrial visual inspection) in
[`edge-gpu-economics-benchmarks`](https://github.com/GPU-IQ/edge-gpu-economics-benchmarks).
Same cost model, same pricing inputs, same date (2026-12-11) — built
this way deliberately so the two results are directly comparable across
workload types, which was the point of building a second workload at
all.

Full numbers: `track_b_results.json` in this directory.
Script: `scripts/track_b_edge_economics.py`.

## What's real here, and what's a proxy

- **Throughput (real, measured):** 66.60 req/s, taken directly from this
  repo's own `results/historical/2026-12-run4-oft-vs-vanilla/
  vllm_concurrency_oft_results.json` at concurrency=32 — the first point
  past the ramp-up in a sweep where concurrency 16 through 256 all land
  in a 61-68 req/s band, so this is the honest plateau figure, not a
  cherry-picked peak.
- **Action-chunk output size (real, derived from the pipeline's own
  constants):** `NUM_ACTIONS_CHUNK=8`, `ACTION_DIM=7`
  (`oft_bench_constants_libero.py`), JSON-encoded to 572 bytes.
- **Input frame size (proxy, flagged):** Track A's actual captured
  camera frames were never persisted to disk (video-save failed
  non-fatally during the eval runs — see `docs/known-issues.md`), so
  this uses a synthetic frame at LIBERO's own real simulation resolution
  (256x256, `env_img_res=256` in `run_libero_eval_custom_vllm.py`),
  JPEG-compressed to 29,732 bytes. This is a stand-in for the real
  frame size, not a measurement of one — flagged rather than presented
  as measured.
- **Pricing:** identical to the companion repo — AWS H100 on-demand
  $6.88/GPU-hr (range $3.93-$12.30 across disagreeing sources), AWS
  egress $0.09/GB first 10TB/month, RTX PRO 6000 Blackwell Workstation
  Edition price ($13,250) as a proxy for the unconfirmed Server Edition
  price.

## Results

**Break-even crossover utilization: 5.7%** (range 3.2-10.0%) — identical
to the inspection-workload benchmark's, because the edge cost model
(bare GPU hardware + power) doesn't depend on which workload runs on it.
What differs by workload is the GPU's own throughput ceiling, not this
crossover point: 66.6 req/s here vs. 154.13 req/s for the simpler
anomaly-scoring workload, because action-chunk generation is a
materially heavier forward pass.

*(Updated 2026-12-11, two corrections: (1) from an earlier 6.7% figure
— the companion repo's power-draw assumption, 450W, turned out to be an
unverified guess rather than a real measurement. A real power capture
found true idle ~29W and active single-stream compute peaking at
~92-105W — 105W is now used. This workload has NOT been independently
power-profiled and, being a heavier forward pass, plausibly draws more
than 105W in reality — flagged in `track_b_results.json`'s
`important_limitation` field rather than left unstated. (2) from 5.8%
to 5.7% — the electricity-rate assumption, $0.14/kWh, was an uncited
"approximate" figure, corrected to $0.0952/kWh after a direct fetch of
[EIA's own table](https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_a)
(U.S. total industrial average, September 2026 preliminary).)*

**Data-reduction ratio: ~52x**, far smaller than the inspection
workload's ~10,434x. An action-chunk response (8 timesteps x 7 action
dimensions of float data) is a much larger payload than a single
anomaly label — this is expected, not a flaw in the measurement, and is
reported directly: **the egress-savings case is real for both workload
types, but is a materially stronger case for sensor-fusion/inspection-
style workloads than for VLA control.**

**Egress savings, two scenarios** (20-site fleet, one GPU saturated
16hr/day each):
- **Scenario A — edge to a single region** (pure internet egress,
  $0.09/GB): **$6,040.40/month** — smaller than the inspection
  workload's $8,347.60/month at a similar fleet size, consistent with
  the smaller data-reduction ratio above.
- **Scenario B — hybrid with a DR/secondary-region replica** (adds
  cross-region replication, ~$0.02/GB, on top of the same internet
  egress leg — a common enterprise DR/compliance pattern independent of
  data origin): **$7,383.00/month**, larger in absolute dollars because
  the cross-region leg scales with the same byte-volume gap filtering
  already created.

The per-site request volume behind both figures (3,836,160 req/day)
assumes a GPU running at its full measured throughput ceiling
continuously — i.e. a line busy enough to keep one shared GPU saturated
(roughly a dozen-robot line, per the earlier research pass's cited
SemiAnalysis figure), not a lightly loaded single robot. Stated
directly in `track_b_results.json`'s `assumption_caveat` field so it
isn't read as a typical site.

**No enterprise discount is applied to the $0.09/GB rate.** A follow-up
deep-research pass ("Enterprise cloud egress discount reality,"
2026-12-11) found no credible, named source disclosing an actual
negotiated commercial-enterprise egress discount — the 20-70% figures
circulating in procurement blogs trace to one unverified content-
marketing site, and committed-use discount programs on all three
hyperscalers structurally exclude or carve out egress from their
standard terms. $0.09/GB is used as the honest list-price anchor
throughout. See the companion repo's `docs/methodology.md` for the full
finding and the research report itself.

## The honest cross-workload conclusion

The fleet-density break-even case holds identically across both
workload types, because it's a property of the edge cost model, not the
workload. The egress-savings case holds for both but is meaningfully
stronger for inspection/sensor-fusion workloads than for VLA/robotics
control, because VLA action-chunk outputs are a larger payload than a
simple classification/anomaly label. A pitch built on this data should
lead with the break-even case as the workload-agnostic claim, and treat
the egress-savings case as workload-dependent, strongest for
continuous-camera / sensor-heavy workloads rather than for control-loop
output.
