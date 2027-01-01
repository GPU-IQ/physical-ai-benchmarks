# Reproducing the robotics studies

This directory separates three levels of evidence. Anyone with the checkout can inspect aggregate tables, recompute headline percentages and run the CPU tests. A custodian with the original private evidence can regenerate the tables. New GPU measurements additionally require the reviewed host environment. No CI job runs inference.

See [the operator guide](../../docs/operator.md) for historical integrity, schemas, packaging, reference model setup and the earlier failed numerical comparison. Historical HF means Hugging Face Transformers (HFT). The adapted vLLM backend serves the same OpenVLA-OFT Spatial policy with multimodal inputs and an action head. It is not a second model or a text generator.

## From the repository root

Use Python 3.12 in a clean virtual environment. Use a byte-preserving checkout (git configuration core.autocrlf=false) for the historical evidence. The example uses PowerShell. Omit EDGE_ROOT when unavailable and report the skipped coverage.

    python -m pip install -e ".[dev]" "numpy==2.4.6"
    python -m pip check
    $env:EDGE_ROOT=(Resolve-Path ../edge02)
    python -m pytest tests research/robotics -q -rs
    python -m compileall -q research/robotics

### Private evidence replay

Set STUDY_ROOT to the evidence directory. Each run ID must occur exactly once at the root or one level down. See [the evidence manifest](evidence.json) for filenames and SHA-256 digests. The input JSONL stays outside Git. Preserve the original checksums, verified markers, environment and logs with each private run. Use standard Python with assertions enabled. Choose unused output paths outside the repository and evidence. Failures leave partial outputs. Require COMPLETE for the selected scope.

    $r="research/robotics"
    python "$r/reproduce.py" "$env:STUDY_ROOT" ../rebuild-all
    python "$r/reproduce.py" "$env:STUDY_ROOT" ../rebuild-queue --only queue01
    python "$r/rescore.py" "$env:STUDY_ROOT/07 Batching/queue01" ../deadlines.csv --ms 75 100 150 200

The last command counts replies by a different deadline on the same trace. It changes neither the admission policy nor the robot trajectory. A dropped request remains in the denominator. The default six deadlines produce [sensitivity.csv](tables/sensitivity.csv). Edit the path for flat evidence layouts.

For the earlier sustained and deadline studies, set NATIVE_ARCHIVE to the private folder of host-*.zip archives containing native05/single and SHA256.json. The reader verifies each selected member. It does not extract archives.

    python "$r/prior/analyze.py" "$env:NATIVE_ARCHIVE" ../rebuild-prior
    foreach ($n in "deadline.csv","windows.csv") {
        if (Compare-Object (Get-Content "$r/tables/$n") (Get-Content "../rebuild-prior/$n") -SyncWindow 0) { throw $n }
    }

## Study map and experimental controls

The replay pilots used one NVIDIA RTX PRO 6000 Blackwell Server Edition on an AMD EPYC 9555 KVM guest with 40 vCPUs and 251 GiB RAM. Two GPUs were visible. Affinity limits are not dedicated cores. No eight-GPU capacity was measured. No external network, battery, physical robot or production SLA was tested. Inputs are archived LIBERO Spatial observations. The checkpoint revision and component digests are in [lock.json](../../src/gpuiq_bench/models/openvla_oft/lock.json).

| Evidence | Analysis and output | Design |
|---|---|---|
| native05 single cases 04-0 through 11-0 | prior/analyze.py, deadline.csv and windows.csv | HFT and adapted vLLM, 2 through 5 sessions. Compare nested 60, 120, 180 and 240 second prefixes of sustained replay. The four-minute window exposes drift beyond a short burst. Prefixes are correlated, not independent runs. Extra delay is arithmetic only. |
| shared01 | aggregate.py, Shared results.csv | Single shared serial worker. Separate saturation from staggered and aligned schedules. Preserve unserved counts. |
| cpu01 | cpu.py, blocks.csv and cpu-sweep.csv | Three shuffled repetitions of nine affinity limits. Ten warmups and 264 measured calls per cell. Median block p99 differs from pooled p99. |
| transfer01 | transfers.py, transfer.csv | Separate CUDA profiler pass. Median of summed copy event durations divided by four predictions at each affinity. No link bandwidth inference. |
| fleet01 | fleet.py, fleet.csv | Three repetitions, 4/16/40 vCPUs, 2/4/8/10/12 clients, aligned and staggered. 19,440 planned requests. |
| batch01 | parity.py, parity.csv | Caps 1/2/4/8 on 132 observations each. Compare continuous normalized axes 0-5 and gripper decisions at physical 0.5. Last group may be smaller. |
| queue01 | queue.py, queue.csv | Three repetitions, 10/12 clients, two schedules, caps 1/4/8. 11,880 planned requests. No affinity sweep. |

### Interpreting batches

Each logical robot requests one 8 by 7 action chunk every 500 ms for 30 ticks per cell. Aligned clients share a scheduled arrival. Staggered clients divide each tick evenly. The dispatcher takes up to the cap from already due requests without waiting to fill a batch. Ten simultaneous arrivals at cap four can produce groups of four, four and two. Actual mean batch size equals completed requests divided by dispatches. A cap of eight can still yield a mean of one.

Measure from scheduled arrival to receipt on one monotonic clock. Requests still waiting at 500 ms are dropped at dispatch. Good means received within 150 ms inclusive. Good plus late plus dropped equals planned. Twelve staggered clients at cap four yielded 784/1080 on time. Aligned clients at the same cap yielded 12/1080. These are inference deadlines, not task successes. A sample peak of board activity is not instantaneous GPU occupancy. Fleet GPU means average the three block means. Board watts exclude the rest of the system.

The numerical engineering targets are continuous absolute p99 at most 0.01, maximum at most 0.05 and exact gripper decisions. Report maximum physical error separately. Replay agreement with archived adapted outputs cannot establish equivalence to HFT. Preserve failed comparisons. For paired task claims use a fresh holdout and a prespecified powered design.

## Modifying the experiments

Keep historical inputs, tables and thresholds immutable. For analysis-only changes copy the analysis into a new study version and test against fixed evidence. For a workload change fork the corresponding driver, monitor, worker builder, validator and tests together. Edit the order grid, seed, 30 ticks, 500000000 ns interval and deadline consistently. Update expected cell counts and request totals. Add a new ID and manifest after independent verification. Never replace the old pins to silence a mismatch.

The [harness](harness/) contains formatted study logic, not a standalone GPU installation. In a fresh approved external native05 workspace the original drivers use sibling a2-02 for locked.py, rows(), setup(), report.json and v02 reference arrays. The monitors require reserved_driver, plan/study/reserved checksum files, a validated reservation and the approved environment. The builders depend on private worker.py and worker.sh and exact source matches. Review generated diffs, pin all inputs and compile before launch. Never edit an existing run. No host keys, worker source, snapshots, raw events or reservation controller are included.

| Study | Builder | Driver and monitor stem |
|---|---|---|
| CPU | build_cpuLaunch.py | cpu_driver01 and cpu_monitor01 |
| Transfers | build_dx.py | transfer_driver and transfer_monitor |
| Fleet | build_fleet.py | fleet_driver01 and fleet_monitor01 |
| Parity | build_batch.py | batch_driver01 and batch_monitor01 |
| Dynamic batching | build_q.py | queue_driver01 and queue_monitor01 |

The shared baseline driver and monitor are prior/serial01.py and prior/monitor01.py. The monitor expects a fresh run ID and an absolute UTC stop epoch, checks idle state and checksum files, and selects GPU 0. Do not invoke a monitor directly without the authorized reservation wrapper. Keep monitoring active. The one historical paused-monitor interval is excluded from uncontended comparisons.

## Next experiment, still pending

Before any closed-loop run freeze the code revision, input digests, container, device IDs, time budget, task and seed list, control frequency, stale-response rule, fallback and completion criteria. Test simulation progression during delays. A host sleep while simulation is frozen is invalid. Pair identical starting states at added 0/5/10/20/40/80/150/250 ms across all ten tasks. Record requested and realized delay including simulator tick quantization. Validate zero-delay trajectories and distinguish waiting from executing old commands. Start with one episode per task per delay for a single strategy. Treat these 80 episodes as feasibility only. Do not assign network provider labels without measured traces. No experiment is started by this document.
