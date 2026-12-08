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
