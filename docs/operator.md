# GPU-IQ Phases 0-2 operator runbook

## Scope and custody

Use a private, absolute, existing results root outside all checkouts. Use a new simple run ID for every attempt. Preserve FAILED, partial directories and stderr. Missing completion or checksum records mean incomplete. Never use a shared writable parent. Hash lists detect accidental edits. Archive their digest separately for tamper resistance. Keep raw observations, environment records, credentials, private sources and checkpoints out of Git.

Audited GPU-IQ/physical-ai-benchmarks b3f778636889d567021e6c624698a910372ce244 and GPU-IQ/edge-gpu-economics-benchmarks b70ce52b21956d1d8eb9763230f79cab264a4c5c matched local clean heads before work. No applicable AGENTS.md found. Both original checkouts and the companion clone stayed clean. Local copies only. No remote freshness claim.

Before execution, run from the isolated primary clone. PowerShell example for this workstation follows. Use fresh filenames. Compare tests/audit.json [byte count, SHA-256] to the report. Missing companion coverage is reported as unavailable or skipped. Never regenerate the baseline in response to a failure.

    python scripts/inventory.py C:\GpuIQ\physical-ai-benchmarks C:\GpuIQ\edge-gpu-economics-benchmarks
    $env:EDGE_ROOT="$HOME\edge02"
    git status -sb
    git -C $env:EDGE_ROOT status -sb

The original working trees contain six CRLF-only differences from Git bytes, listed in inventory-after.json. No untracked results. Use git -c core.autocrlf=false clone --no-hardlinks with a fresh destination for exact byte tests. Audit covers all 20 primary evidence files plus the original schema and six companion files. Preserve even invalid observations. Run 4 concurrency 32 has three repeated round durations in 96 rows. Exclude these from independent request tails. Historical HF 283/500 and custom 227/500 are unpaired aggregates. Synthetic inspection TP/FP/TN/FN = 10/11/279/0.

Do not execute companion scripts. Some overwrite relative JSON outputs or /workspace/logs, others contact network targets. Track B now requires --run-dir with a fresh absolute path and installed core plus Pillow. Calculation unchanged. No authorization to rerun it here.

## Clean CPU setup and verification

PowerShell, Python 3.12 and uv. Choose unused environment and output names. Use the original checkout only as a read-only source.

    Set-Location "$HOME\bench02"
    uv venv --python 3.12 ../cpu-dev
    uv pip install --python ../cpu-dev/Scripts/python.exe -e ".[dev]"
    $env:PATH="$HOME\cpu-dev\Scripts;$env:PATH"
    $env:EDGE_ROOT="$HOME\edge02"
    pytest -q -rs
    ruff check src tests
    mypy src
    uv build --wheel --out-dir ../wheels02
    uv venv --python 3.12 ../cpu-wheel
    uv pip install --python ../cpu-wheel/Scripts/python.exe (Get-Item ../wheels02/*.whl).FullName
    Set-Location ..
    $env:PATH="$HOME\cpu-wheel\Scripts;$env:PATH"
    uv pip check --python cpu-wheel/Scripts/python.exe
    gpuiq-bench --help
    gpuiq-bench list-models
    gpuiq-bench validate --manifest bench02/docs/examples/v1.json
    gpuiq-bench validate --manifest bench02/docs/examples/v2.json
    gpuiq-bench smoke --root "$HOME" --run-id smoke03 --dry-run
    gpuiq-bench smoke --root "$HOME" --run-id smoke03
    gpuiq-bench verify-bundle "$HOME\smoke03"

The duplicate smoke command must exit nonzero. Synthetic records exercise five terminal paths with a deterministic test clock option. No measured values may be derived. The statistical verify command and general run remain stubs. The v2 schema covers the two implemented profiles. A wheel outside Git records unknown commit. Archive the wheel hash and checkout diff alongside the run. Keep packaged CLI YAML and schema copies synchronized with source.

## Authorized host only

No host, asset download, paid run or GPU use is authorized by this document. Obtain host, isolated environments, assets, disk quota, GPU UUID, simulator renderer and run budget first. Linux commands assume absolute ROOT, HF, SERVE, SNAPSHOT and immutable ASSETS revision supplied by the operator. Keep 15% free and reserve 150-250 GB for initial work. Capture a private log in a fresh directory with shell noclobber.

    set -euo pipefail
    set -C
    mkdir "$ROOT/preflight01"
    python scripts/host_inventory.py "$ROOT" "$HF/bin/python" "$SERVE/bin/python" > "$ROOT/preflight01/host.json"
    "$HF/bin/python" -m pip check
    "$SERVE/bin/python" -m pip check
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MUJOCO_GL=egl
    "$HF/bin/gpuiq-bench" doctor --backend hf --disk "$ROOT" --checkpoint "$SNAPSHOT"

Null means unknown. Inspect topology and driver, exact wheel versions, CUDA runtime, SM compatibility and isolated imports. Review resolver dry runs first. Historical torch/vision/audio triples 2.9.1/0.24.1/2.11.0 and 2.14.0/0.29.0/2.11.0 are unverified. Do not install these extras blindly. Docker contexts are repository root with -f docker/training.Dockerfile or -f docker/vllm-serving.Dockerfile. Builds blocked pending compatibility and a working daemon. Do not merge environments or modify shared caches.

Candidate physical-ai-benchmarks-hardware-manifest.json in the user home, SHA-256 62c291973ec9cfe809e4fcae0d46334bf2fe896884097f0b19d53af877feb2a0, self-reported schema 0.1.1 dated 2026-12-08. Originality, current host inventory, license and generating command unknown. Recover openvla_oft_vllm.py, run_libero_eval_custom_vllm.py, libero_control_loop_standalone.py, probe_reference_capture.py, probe_custom_vllm.py, profile_oft_bottleneck.py, train_bench_oft.py and oft_bench_constants_libero.py. Hash each read-only, record owner, source commit, modifications, license, dependencies and redacted invocation. Review interfaces and rights before import. All eight unknown here. Custom doctor (--backend vllm) intentionally fails until reviewed.

## Reference eligibility correction

The initial hardware pilot in phase2-20261228-2339 is diagnostic only. Keep it immutable.
A0 demonstrated mechanics, but the 6/10 trial cannot qualify the reference. The installed
Llama module SHA-256 was b5fb3c99e3e118d5ee6fd67874ad298fb83282ec0ca8e8c668c2cd63a0f5b609,
identical to stock Transformers v4.40.1. The OFT fork changes SDPA to attend bidirectionally
while retaining padding exclusions. Its version string alone cannot distinguish these builds.
The current adapter checks the [pinned fork source](https://github.com/moojink/transformers-openvla-oft/blob/bc339d9ad707454c0c115970db43c260067c61ab/src/transformers/models/llama/modeling_llama.py)
and the active SDPA class in every layer. Never replace files in a shared environment.
An isolated reviewed fork is required. Repeat A0 under the corrected condition.
The [paper, Table I](https://arxiv.org/html/2502.19645v1) reports 97.6% Spatial.
The hardware, runtime and seed design differ here. The historical 283/500 remains unexplained.

Before any new outcomes freeze the pilot design. Use all ten Spatial tasks, seed 7,
initial state indices 0 through 4, no restarts for task failures. Treat the index 0
subset as a paired diagnostic against the previous ten, not independent replication.
Record state and rendered-view hashes, simulator and model revisions, effective mask,
driver, GPU UUID, complete software inventory and any local source differences.
Report all attempted episodes and aborts. Never pool pilot and full-run counts.
For confirmatory work prespecify a fresh holdout, uncertainty method and independent
replication before inspecting it. The simulator helper fixes env.seed(0), so changing
the outer seed alone does not establish independent simulator replication.
Do not infer a causal effect on historical results without verifying the historical
runtime and controlling other differences.

## A0 then A1

Review [upstream OFT](https://github.com/moojink/openvla-oft/tree/e4287e94541f459edc4feabc4e181f537cd569a8), its Transformers fork, SETUP.md and LIBERO.md. Stage audited source on PYTHONPATH, LIBERO simulator and default initial states in an approved HF environment. Set CUDA_VISIBLE_DEVICES to the assigned device. Record renderer allocation and overhead. The [Spatial snapshot](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial/tree/6d0231af0e48c5985f1ff86908f4674b84bc049b) must be local. lock.json pins merged shards, L1 head, projector, processor, tokenizer and statistics from public metadata and small files. No separate LoRA injection. Verify actual bytes before loading. Capture package lock, simulator asset hashes, stdout/stderr and sanitized command externally.

    reference() {
      "$HF/bin/python" -m gpuiq_bench.models.openvla_oft.reference --root "$ROOT" --snapshot "$SNAPSHOT" --assets-revision "$ASSETS" --seed "$1" --stage "$2" --run-id "$3"
    }
    reference 7 A0 spatial-a0-01
    "$HF/bin/gpuiq-bench" validate --manifest "$ROOT/spatial-a0-01/manifest.json"
    "$HF/bin/python" - "$ROOT/spatial-a0-01" <<'PY'
import sys,json,pathlib,hashlib
p=pathlib.Path(sys.argv[1])
s=json.loads((p/'checksums.json').read_bytes())
if s!={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in p.iterdir() if f.name!='checksums.json'} or json.loads((p/'status.json').read_bytes())!='complete':
    raise SystemExit('incomplete or changed')
PY

Review each stage separately before authorizing the next. No automated promotion. A0 needs CUDA operation, reset, distinct rendered RGB views, verified manifest and one finite 8 x 7 chunk. Inspect 180-degree rotation, JPEG and Lanczos resize to 224, 90% area crop, agent then wrist, XYZ plus axis-angle plus two finger positions, upstream normalized proprio bounds, libero_spatial_no_noops and inverted binary gripper. Ten settling steps, env seed 0 as upstream, eight open-loop actions until done or 220 steps. Never mix Bridge 5 x 7. A1 commands, one per new approval and after previous reconciliation, are

    reference 7 1 spatial-one-01
    reference 7 5 spatial-five-01
    reference 7 50 spatial-full-01
    reference 13 50 spatial-replica-01

Repeat checksums and inspect every attempted episode including aborts. Freeze seed list and compare against the matching Spatial paper protocol before acceptance. Historical 56.6% remains unreproduced. Cross-suite numbers cannot serve as its target.

## A2 then A3

In gpuiq_bench.models.openvla_oft.gates call freeze_corpus(records, fresh_absolute_path) with 100-1000 private JSON-compatible observations. Include all names from tasks.json, both critical bowls, phase contact and gripper-transition, robot, episode, request, task, order ["agentview","wrist"], both named raw RGB8 arrays and state[8]. Archive returned digest independently. After custom review pass compare_corpus(path, digest, policy.replay, reviewed_custom_callable) identical bytes per observation. Consume the iterator completely and retain all reports and failures. Require exact IDs, tokens, order, pixels, masks, normalized state and gripper. Review intermediate availability and physical errors. Frozen normalized continuous p99 <= 0.01 and max <= 0.05 are per-chunk debugging targets only. Never tune on holdout or claim safety.

For pilot pairing use JSONL from both arms with task, init, seed, delay_ms=0, arm hf/custom, outcome success/failure/abort and optional exclude reason. Check asset identities first. Run outside the checkout with the installed package.

    python -c 'import json,sys; from gpuiq_bench.models.openvla_oft.gates import paired; print(json.dumps(paired([json.loads(x) for f in sys.argv[1:] for x in open(f)]),indent=2))' "$HF_EPISODES" "$CUSTOM_EPISODES"

Intention-to-test includes aborts as failures. Sensitivity removes excluded pairs symmetrically. Balanced task by seed bootstrap lower bound is exploratory. Pilot independent n uses discordance and 80% power before clustering. Require robotics-owner margin approval, independent seed blocks, frozen exclusions, clustered power simulation and prespecified confirmation before using a one-sided 95% lower bound strictly above -0.02. Analysis deliberately returns inconclusive. No acceleration or equivalence claim. Retain custom failures and use only separately qualified HF results.

## GPU utilization

Future HF runs record gpu.jsonl and gpu-summary.json during model setup and evaluation.
The device UUID selects the NVIDIA board independently of CUDA ordinal remapping.
The target interval is one second. Inspect monotonic gaps, missing readings and other device users.
The mean is over valid polls only. A zero is valid. Null is unavailable.
Report sample count and actual coverage, mean and sampled peak GPU activity, memory activity,
allocated VRAM, board watts and temperature. Short bursts may be missed.
These board readings cannot establish model FLOPS, energy per request or whole-host energy.
Already active runs use separate checksummed files. Never backfill missing history.

## A2 replay handoff, December 29

A2 failed. No A3 authorization follows from this result. Treat both 490/500 HF runs
as repeated measurements of the same 500 initial states. The action traces were
identical for both seeds. Custom parity requires separate evidence.

Hardware session a2-01 contains the isolated implementation, logs and private trace
pairs. Never commit or publish that directory. The recovered host adapter has no
verified source commit or standalone license. Its vendored components cite MIT
OpenVLA-OFT. The private copy retains the OFT license. See provenance.txt and
runtime.sha256 for exact inputs. External reuse remains unresolved.

The original corpus used two literal delimiter bytes instead of LF. Preserve it.
Original SHA-256 ce891f02b296ea139efe6acbf2bf389dbf8fdc003fd78e184de13bfe68bc1a24.
The corrected replay file has exactly the same ordered 278 JSON payloads, SHA-256
ff13e454e8490af1383503cb57bfdccdc017feda284ec04200c668c95e5b3871.
Only the delimiter changed. Both engines checked the corrected digest and the
Spatial checkpoint lock. Use the fixed writer for future independent corpora.

For read-only verification inside the approved container, from the session root

    cd a2-01
    sha256sum -c --quiet validation.sha256
    sha256sum -c --quiet session-final.sha256
    sha256sum -c --quiet runtime.sha256
    sha256sum -c --quiet provenance.txt
    /workspace/venv/bin/python compare.py hf2 v02 278

The equivalent CPU comparison in the updated wheel, with trace paths on an
authorized machine, is

    python -m gpuiq_bench.models.openvla_oft.trace_report "$HF_TRACE" "$VLLM_TRACE" 278

The numeric threshold flag covers continuous actions only. Check every structural
mismatch, mask, gripper and identity separately. Test vectors use single requests,
no prefix cache and no batching. Full attention mask equality and cross-robot
isolation are unproven. The vLLM pooling runner uses its own marker 31744 for step
pooling where HF uses placeholder 1. Comparing text IDs and expected insertion order
does not constitute full token equality.

For an authorized reproducibility rerun create a fresh sibling under the same
isolated benchmark root. Check GPU 0 is free, use the same device UUID and container,
and preserve both old and new artifacts. Never invoke legacy evaluation defaults.
Use the original reference environment and the isolated package overlay.

    set -euo pipefail
    set -C
    umask 077
    old="$PWD"
    mkdir "$old/../$NEW_ID"
    cd "$old/../$NEW_ID"
    cp -r "$old/isolated" .
    cp "$old"/{hf2.py,custom.py,shared.py,compare.py,measure.sh,serve.sh,replay.jsonl} .
    export CUDA_VISIBLE_DEVICES="$APPROVED_GPU_UUID" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 PYOPENGL_PLATFORM=egl TF_FORCE_GPU_ALLOW_GROWTH=true
    export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/hf"
    export PYTHONPATH="$(realpath ../pkg):/workspace/openvla-oft:/workspace/LIBERO"
    /workspace/venv/bin/python -u hf2.py >hf2.log 2>&1
    grep 'HF done equal 278' hf2.log
    bash measure.sh v02 278
    grep 'VERIFIED ENCODER-ONLY 32' v02.log
    /workspace/venv/bin/python compare.py hf2 v02 278 >report.json
    sha256sum hf2/*.npz v02/*.npz v02.log v02-gpu.csv report.json >validation.sha256
    sha256sum -c --quiet validation.sha256

Interpret this as a diagnostic replay, never as a performance trial. The GPU
sample file covers the custom run including startup and trace capture. There
was no equivalent device sampler for the HF replay. Do not infer speedup.
The frozen p99 and maximum normalized continuous limits were 0.01 and 0.05.
Observed 0.033203125 and 0.06640625 with two gripper decision disagreements.
Keep the failed result. Use separate debugging fixtures for runtime isolation.
Freeze a new independent holdout before confirmation. Do not tune these thresholds.
