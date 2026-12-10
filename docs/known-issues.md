# Known issues and documented workarounds

Confirmed, real issues encountered standing up this project's environments
on the Charter GPU hardware (2× RTX PRO 6000 Blackwell). Recorded here so
nobody re-discovers them the hard way; referenced from
`docker/training.Dockerfile`, `docker/vllm-serving.Dockerfile`, and
`pyproject.toml`.

## Training environment

- **Ubuntu 22.04's packaged `python3.11` is frozen at `3.11.0~rc1`**,
  missing `sys.get_int_max_str_digits` (landed in the 3.11.0 final
  release). This breaks `torch._dynamo`'s polyfills loader on import,
  sometimes manifesting as a confusing `ValueError: Duplicate dispatch rule
  for <built-in function intern>` depending on import order. Tolerated (not
  worked around) in the training image because this project's training
  usage doesn't need `torch.compile`/`_dynamo`.
- **`dlimp` depends on plain `tensorflow`, not `tensorflow-cpu`.** A plain
  `pip install dlimp` silently reinstalls full GPU TensorFlow on top of an
  existing `tensorflow-cpu` install, corrupting it (two different wheel
  builds mixed in the same `site-packages/tensorflow/` directory, not just
  a benign double-registration). Fix: install `tensorflow-cpu==2.15.0` +
  pinned `tensorflow-datasets`/`tensorflow-metadata`/`protobuf` first, then
  `pip install --no-deps git+https://github.com/moojink/dlimp_openvla.git`.
- **`timm` must be ≥1.0 for Blackwell (sm_120)-compatible torchvision**, but
  OpenVLA's own `modeling_prismatic.py` hard-codes an exact-version
  allowlist (`{"0.9.10", "0.9.11", "0.9.12", "0.9.16"}`) that rejects 1.0.x.
  The allowlist must be patched to include the real installed version.
  Separately, `timm`'s `get_intermediate_layers` return type changed from
  `tuple` (0.9.x) to `list` (1.0.x) — OpenVLA's `unpack_tuple` helper only
  unwraps `tuple`, silently passing a length-1 list through unchanged into
  a `torch.cat` call that then throws `TypeError: expected Tensor ... but
  got list`. Both must be patched for any checkpoint using
  `modeling_prismatic.py` with `timm>=1.0`.
- **`trust_remote_code=True` re-syncs `modeling_prismatic.py` (and sibling
  files) from the checkpoint directory into
  `~/.cache/huggingface/modules/transformers_modules/.../` on every load.**
  Patching the cache copy doesn't stick — patch the source file in the
  checkpoint directory itself, then delete the stale cache copy once.
- **flash-attn is not used.** Classic `flash-attn` 2.x has no sm_120
  codegen; `flash-attn-4` 4.0.0b13 installs as a prebuilt wheel but its
  bundled `nvidia-cutlass-dsl` has a version mismatch
  (`cutlass.cute.core` missing a `ThrMms` attribute its own code expects),
  and its API (`flash_attn.cute`) isn't what `transformers`'
  `attn_implementation="flash_attention_2"` calls anyway. Decision:
  `attn_implementation="sdpa"` (PyTorch native) — stable and correct on
  Blackwell, just not flash-attention-kernel-specific throughput numbers.
  This is itself a legitimate benchmark finding about this hardware
  generation's kernel-library maturity, not a shortcut.

## vLLM serving environment

- **Requires a real Python ≥3.11.0 final**, not Ubuntu 22.04's frozen
  3.11.0rc1 (see above) — use `deadsnakes` for a genuine Python 3.12 build.
  If a future vLLM/torch stack's failure mode looks like a version
  incompatibility, check `python3.11 --version` isn't silently an rc1 build
  before debugging anything else.
- **`vLLM`'s LoRA loader hard-rejects adapters with any module name it
  doesn't recognize** (`check_unexpected_modules`, raises rather than
  silently skipping unrecognized modules). Adapters trained with
  `target_modules="all-linear"` against a model with a raw-timm vision
  backbone are not loadable at all — restrict `target_modules` to the
  language-decoder's standard projection names
  (`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,lm_head`) when
  training adapters intended for vLLM serving.

## vLLM serving environment — LIBERO/mujoco/robosuite stack (2026-12-10)

Track A's correctness run needed the full LIBERO simulation stack
(`libero`, `robosuite`, `mujoco`, `tensorflow-cpu`, `bddl`, `gym`, etc.)
inside `venv-vllm` too, not just the training venv — the custom vLLM model
needs to drive the same closed-loop control as the reference eval.

- **No prebuilt `mujoco==2.3.7` wheel exists for Python 3.12** (`venv-vllm`'s
  interpreter) — only up to cp311. Built from source instead: downloaded the
  native MuJoCo 2.3.7 release tarball, set `MUJOCO_PATH`/`MUJOCO_PLUGIN_PATH`,
  and `pip install mujoco==2.3.7 --no-deps --no-binary mujoco`, which in turn
  needed `cmake`, `libx11-dev`/`libxrandr-dev`/`libxinerama-dev`/
  `libxcursor-dev`/`libxi-dev` (glfw3's CMake `find_package(X11)`), and
  `libgl1-mesa-dev`/`libglu1-mesa-dev` (`GL/gl.h` for mujoco's `simulate`
  target) installed first.
- **`mujoco` and `vllm` segfault if imported in the wrong order in the same
  process.** Both statically link their own copy of abseil-cpp; whichever
  loads first wins symbol resolution. `import mujoco` then `import vllm` →
  segfault (confirmed reproducibly, isolated down to exactly these two
  imports with no other code involved). `import vllm` first, then
  `mujoco`/`robosuite`/`libero` → works. This is the reverse of what's
  "natural" to write, and the crash gives no useful traceback (just SIGSEGV),
  so this is easy to lose hours to — any new script that uses both must
  import `vllm` first, always.
- **Importing `experiments.robot.openvla_utils`/`robot_utils`/
  `run_libero_eval` directly in `venv-vllm` also segfaults**, even with the
  import-order fix above — not an abseil issue this time, but because those
  modules transitively import `prismatic.extern.hf.modeling_prismatic`
  (written for `transformers==4.40.1`), which is incompatible with
  `venv-vllm`'s `transformers==5.22.2`. Fix: don't import those modules at
  all from `venv-vllm`; copy the small set of actually-needed, torch/
  transformers-free control-loop and preprocessing functions into a
  standalone module (`libero_control_loop_standalone.py`) instead of
  reusing the originals by import.
- **`NUM_ACTIONS_CHUNK` differs by robot platform and is read at import
  time, not configurable via env var.** `oft_bench_constants.py` hardcodes
  bridge_orig's value (5); LIBERO's real value is 8
  (`prismatic/vla/constants.py`'s `LIBERO_CONSTANTS`). Since this constant
  sizes the action-placeholder-token count baked into the prompt at
  class-definition time, serving a LIBERO checkpoint through
  `openvla_oft_vllm.py` silently uses the wrong chunk length unless a
  parallel constants module (and a parallel copy of the model file/action
  head file that import from it) is used. Symptom if missed: `RuntimeError:
  shape '[1, 5, -1]' is invalid for input of size 229376` inside the action
  head's `predict_action`.
- **Checkpoint's `action_head--*.pt`/`proprio_projector--*.pt` state dicts
  are saved with a `module.` prefix** (DDP-wrapped at save time) that the
  bare `L1RegressionActionHead`/`ProprioProjector` classes' keys don't have.
  `load_state_dict` fails with "Missing key(s)... Unexpected key(s):
  module.model...". Fix: strip the `module.` prefix from every key before
  loading.
- **vLLM defaults to `limit_mm_per_prompt={"image": 1}` for this model
  family** (vanilla OpenVLA's own `get_supported_mm_limits` caps at 1), so a
  2-image LIBERO observation (`full_image` + `wrist_image`) fails with `At
  most 1 image(s) may be provided in one prompt` even when
  `limit_mm_per_prompt={"image": 2}` is passed as an engine arg — the
  engine-arg limit is `min()`-ed against the model class's own declared
  limit. Fix: override `get_supported_mm_limits` in the LIBERO-specific
  processing-info subclass to report `None` (uncapped) for `image`.

## Nsight Compute / profiling

- **`ERR_NVGPUCTRPERM` inside a Docker container is usually a missing
  `CAP_SYS_ADMIN` capability, not the NVIDIA driver's
  `RmProfilingAdminOnly` setting.** Docker drops this capability from
  containers by default regardless of the UID running inside. Add
  `--cap-add=SYS_ADMIN` to the container rather than changing any host-wide
  driver/security parameter. See `docker/README.md`.

## Dataset provenance

- **Verify the exact TFDS dataset name a bucket declares before trusting
  it matches an OXE config.** `gs://gresearch/robotics/bridge/0.1.0/`'s raw
  features (`image` single key, raw `state` shape-7) do not match any of
  OpenVLA's registered OXE configs (`bridge_oxe`/`bridge_orig`/
  `bridge_dataset`, which expect `image_0`+`image_1` and a transform-sliced
  state). The correct source is `gs://gresearch/robotics/bridge_data_v2/`
  (TFDS name `bridge_data_v2`). `RLDSDataset` requires the physical files
  to be named `{dataset_name}-{split}.tfrecord-{i:05d}-of-{N:05d}` matching
  a config's registered name — a mismatched bucket downloads successfully
  but is silently unusable for training until renamed and
  `dataset_info.json` is patched to match.
