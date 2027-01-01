"""Run only on the approved Linux host. JSON to stdout, no hostnames or environment dumps."""

import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def query(*command):
    try:
        return subprocess.check_output(
            command, text=True, timeout=30, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


if __name__ == "__main__":
    disk = shutil.disk_usage(sys.argv[1])
    print(
        json.dumps(
            dict(
                os=platform.system(),
                cpu=query("lscpu"),
                ram=query("free", "-b"),
                disk_free=disk.free,
                disk_total=disk.total,
                gpu=query(
                    "nvidia-smi",
                    "--query-gpu=uuid,name,driver_version,memory.total",
                    "--format=csv",
                ),
                topology=query("nvidia-smi", "topo", "-m"),
                cuda=query("nvcc", "--version"),
                environments=[
                    dict(
                        name=Path(exe).parent.parent.name,
                        python=query(exe, "--version"),
                        packages=query(exe, "-m", "pip", "list", "--format=json"),
                        build=query(
                            exe, "-c", "import torch; print(torch.__version__, torch.version.cuda)"
                        ),
                    )
                    for exe in sys.argv[2:]
                ],
            ),
            indent=2,
        )
    )
