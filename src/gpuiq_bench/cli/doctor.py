"""`gpuiq-bench doctor` — real environment checks, not a stub.

Verifies rather than assumes, per spec §5: does not claim a GPU/driver/
package is present without actually probing for it.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from dataclasses import dataclass


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str


def _first_line(text: str, fallback: str) -> str:
    text = text.strip()
    return text.splitlines()[0] if text else fallback


def _run(cmd: list[str]) -> tuple[bool, str]:
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            return False, _first_line(result.stderr or result.stdout, "non-zero exit")
        return True, _first_line(result.stdout, "ok")
    except FileNotFoundError:
        return False, "not found on PATH"
    except subprocess.TimeoutExpired:
        return False, "timed out"


def run_checks() -> list[CheckResult]:
    checks: list[CheckResult] = []

    ok, detail = _run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    checks.append(CheckResult("nvidia-smi / GPU visible", ok, detail))

    ok, detail = _run(["docker", "--version"])
    checks.append(CheckResult("docker", ok, detail))

    ok, detail = _run(["nsys", "--version"])
    checks.append(CheckResult("nsight systems (nsys)", ok, detail))

    ok, detail = _run(["ncu", "--version"])
    ncu_detail = detail
    if not ok:
        ncu_detail = f"{detail} (needs --cap-add=SYS_ADMIN if containerized, see docker/README.md)"
    checks.append(CheckResult("nsight compute (ncu)", ok, ncu_detail))

    for module_name, extra in [
        ("torch", "training or serving-vllm"),
        ("transformers", "training or serving-vllm"),
        ("vllm", "serving-vllm"),
        ("tensorflow", "training (tensorflow-cpu)"),
    ]:
        found = importlib.util.find_spec(module_name) is not None
        detail = "importable" if found else f"not installed - expected in the [{extra}] environment"
        checks.append(CheckResult(f"python module: {module_name}", found, detail))

    checks.append(
        CheckResult(
            "disk space on CWD filesystem",
            shutil.disk_usage(".").free > 20 * 1024**3,
            f"{shutil.disk_usage('.').free / 1024**3:.1f} GB free",
        )
    )

    return checks


def preflight(backend, checkpoint, disk):
    import sys

    from gpuiq_bench.models.openvla_oft.spatial import verify_snapshot

    modules = "torch, torchvision, torchaudio, transformers, " + (
        "prismatic" if backend == "hf" else "vllm"
    )
    for name, code in [
        ("imports", "import " + modules),
        ("CUDA", "import torch; print(torch.ones(1,device='cuda').item(), torch.version.cuda)"),
        (
            "EGL",
            "import os; os.environ['MUJOCO_GL']='egl'; import mujoco; "
            "m=mujoco.MjModel.from_xml_string('<mujoco/>'); r=mujoco.Renderer(m); "
            "r.update_scene(mujoco.MjData(m)); print(r.render().shape); r.close()",
        ),
    ]:
        yield CheckResult(name, *_run([sys.executable, "-c", code]))
    usage = shutil.disk_usage(disk)
    yield CheckResult("disk", usage.free >= max(150 * 10**9, 0.15 * usage.total), str(usage.free))
    try:
        if not checkpoint:
            raise ValueError("missing --checkpoint")
        verify_snapshot(checkpoint)
        yield CheckResult("snapshot", True, "Spatial hashes verified")
    except (ValueError, OSError) as exc:
        yield CheckResult("snapshot", False, str(exc))
    if backend == "vllm":
        yield CheckResult("custom OFT", False, "unreviewed or unavailable")
