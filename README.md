# GPU-IQ Physical AI Benchmark Lab

**When does proximity to a GPU improve robotic task completion?** We study how serving software, request timing and compute placement affect robots that share an inference service. The current measurements cover inference on recorded observations. The [closed-loop pilot](research/robotics/delay.md) tests whether response delays change task outcomes in a simulator.

[Study methods and tables](research/robotics/README.md) | [Operator guide](docs/operator.md) | [Proposed software architecture](research/robotics/architecture.md) | [Historical evidence](results/historical/README.md)

## What the measurements show

Ten simulated clients sent two observations per second each to a shared model. When the clients spaced requests evenly, **900 of 900** sequential responses arrived within 150 ms. When all clients sent requests together, **269 of 900** met the same deadline. The offered load was identical.

| Clients | Arrival pattern | Sequential | Batch limit 4 | Batch limit 8 |
|---:|---|---:|---:|---:|
| 10 | Staggered | 100% | 100% | 100% |
| 10 | Synchronized | 29.89% | 9.78% | 0% |
| 12 | Staggered | 6.02% | 72.59% | 59.44% |
| 12 | Synchronized | 18.70% | 1.11% | 0% |

Each cell pools three 15-second windows. The denominator includes late and dropped requests. A **batch limit** caps how many pending requests the server processes together. It dispatches immediately without waiting for a full batch. For ten staggered clients, average batch size stayed at one under every limit. For twelve staggered clients, a limit of four yielded an average of 1.99. [Counts, batch sizes and action errors](research/robotics/tables/queue.csv) · [Other deadlines](research/robotics/tables/sensitivity.csv)

The 150 ms target is exploratory. A timely prediction can still be wrong. These short runs cannot establish production fleet capacity, battery savings, safe operation or a network advantage for any provider.

## Experimental setup

- **Policy.** [OpenVLA-OFT 7B for LIBERO Spatial](src/gpuiq_bench/models/openvla_oft/lock.json) consumes an external view, a wrist view, robot state and a task instruction. It predicts eight timesteps with seven action values each.
- **Serving.** Hugging Face Transformers (HFT) provides the reference implementation. The adapted vLLM path uses a multimodal processor, proprioception projector and action head. The table above compares dispatch policies within that adapted path. It does not compare two models.
- **Hardware.** Replay used one NVIDIA RTX PRO 6000 Blackwell Server Edition. The KVM guest exposed two GPUs, 40 AMD EPYC 9555 vCPUs, 251 GiB RAM and one NUMA domain. A vCPU limit does not establish the number of dedicated physical cores needed.
- **CPU sensitivity.** Four vCPUs reached 21.19 predictions/s versus 21.80 at 40. Median block p99 fell from 60.21 ms at four to 50.46 ms at sixteen. [CPU sweep](research/robotics/tables/cpu-sweep.csv) · [Concurrency and sampled GPU utilization](research/robotics/tables/fleet.csv)

## Correctness and limitations

In the [historical simulation](results/track-a-libero-spatial-correctness-2026-12-10/RESULTS.md), HFT succeeded in 283/500 trials and adapted vLLM in 227/500. The 11.2 percentage point gap is descriptive. The unpaired totals cannot identify the cause. The [operator guide](docs/operator.md) retains the failed numerical comparison. Later [batch checks](research/robotics/tables/parity.csv) compare with archived adapted outputs and cannot establish equivalence to HFT.

Preserve failed runs and record exclusions. Keep synthetic checks separate from measurements. Cite the exact commit, workload, sample size, deadline and [limitations](results/historical/README.md) when using these results.

## Research plan

| Study | Hypothesis | Evidence still needed |
|---|---|---|
| Shared infrastructure | Scheduling can increase useful work per GPU-hour | Sustained trials with jitter, multiple GPUs, task outcomes and wall energy |
| Edge and cloud | Delay changes success differently across tasks | Paired closed-loop simulation with time advancing during inference, then measured network traces |
| Embedded compute | Offloading can reduce onboard energy at comparable success | Matched local and remote trials on Orin Nano and Thor including radio, encoding and thermal costs |

The [robot-side policy proposal](research/robotics/architecture.md) covers fallback and observation freshness. Operator integration and AMD accelerator qualification are pending. The [track roadmap](docs/roadmap.md) describes broader goals. Use the CLI to check implementation status.

## Get started without a GPU

From a checkout of this revision, use a fresh Python 3.12 virtual environment. Preserve original file bytes with Git's `core.autocrlf=false` when cloning.

```bash
python -m pip install -e ".[dev]" "numpy==2.4.6"
python -m pip check
python -m pytest tests research/robotics -q -rs
gpuiq-bench list-models
gpuiq-bench list-tracks
python research/robotics/reproduce.py --help
```

The companion integrity test skips when `EDGE_ROOT` is unset. Point it at a byte-preserving checkout of [the companion repository](https://github.com/GPU-IQ/edge-gpu-economics-benchmarks/tree/b70ce52b21956d1d8eb9763230f79cab264a4c5c) for full coverage.

### Reproduce or modify a study

1. **Inspect the results** using the [aggregate tables](research/robotics/tables/) and CPU tests in this checkout.
2. **Rebuild the tables** from the original private evidence using the [replay guide](research/robotics/README.md). The verifier checks pinned input hashes. Use `rescore.py` to change a deadline on saved responses without running a GPU.
3. **Run a new experiment** under a fresh ID with a versioned workload and approved hardware. Follow the [operator guide](docs/operator.md). Keep HFT and vLLM in [separate environments](docs/adr/0001-dual-dependency-environments.md). The repository excludes weights, private worker code and raw study bundles. Replaying the full GPU experiment requires those dependencies.

## Project information

[Research references](research/references.bib) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Citation](CITATION.cff) · [Apache 2.0 license](LICENSE) · [Third-party notices](NOTICE)
