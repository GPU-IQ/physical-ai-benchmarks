# Closed-loop timing feasibility pilot

This is a protocol for a simulator experiment. It does not measure network latency. Use the adapted OpenVLA-OFT worker, one GPU, one client, seed 7 and initial-state index 5 for each of the ten LIBERO Spatial tasks. Settle for ten steps. Start a fresh external output directory under the operator reservation. No robot is connected.

The private adapter bootstrap supplies the environment factory, suite, listener, worker, connection, numerical libraries and JSONL writer. In a fresh operator workspace assemble delay_driver01.py from the initialization prefix of the reviewed custom.py before the arm assignment, omitting its redundant output mkdir, followed by [delay_loop.py](harness/delay_loop.py). The [monitor](harness/delay_monitor01.py) requires the same private reservation and guard dependencies as the replay studies. Hash driver, monitor, worker.py and worker.sh into delay01.sha256. The checkout alone cannot launch the GPU worker.

## Timing and controls

Before the feasibility grid, send the same reset observation at zero, one and five waiting ticks. Require finite 8 by 7 predictions, matching actions within 0.0001 and measured simulator time changes within one microsecond of the expected duration. For each task shuffle the eight nominal delays with seed 700 plus task index. Check the paired initial views and state by digest.

| Requested ms | Wait ticks per chunk | Simulated wait ms |
|---|---:|---:|
| 0 | 0 | 0 |
| 5, 10, 20, 40 | 1 | 50 |
| 80 | 2 | 100 |
| 150 | 3 | 150 |
| 250 | 5 | 250 |

After submission, advance simulated time with zero relative motion and the previous gripper command. Round up to the next 20 Hz control tick. Receive the prediction after those steps and execute up to eight actions. Stop at success or 220 post-settling steps including waiting. Near termination the remaining budget can truncate a wait. Host timestamps include the caller's simulated waiting work. Use simulator time for imposed delays. Zero imposed wait still incurs real inference time.

The 80 episodes cover **50 distinct task and tick pairs**. Never treat the four one-tick labels as independent latency levels or independent seeds. The fixed budget means fewer action opportunities at longer waits. A change in success cannot isolate stale observations from time lost waiting. Separate these mechanisms before a confirmatory experiment.

## Verification

After checksum verification on a private copy, run the following from the checkout using an unused output filename outside Git.

    python research/robotics/check_delay.py /absolute/path/to/delay01 /external/new-report.csv

The script checks all recorded waits, actions, pairing and step counts. Keep the full request, preflight, summary, resource and checksum files private. Retain failed runs and restart with fresh IDs. Do not combine data across attempts.
