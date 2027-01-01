"""Record board-wide NVIDIA counters independently of episode boundaries."""

import json
import math
import re
import subprocess
import threading
import time
from datetime import UTC, datetime

FIELDS = dict(
    gpu_pct="utilization.gpu",
    memory_busy_pct="utilization.memory",
    used_mib="memory.used",
    total_mib="memory.total",
    watts="power.draw",
    limit_w="power.limit",
    temp_c="temperature.gpu",
)


def sample(uuid, run, query=subprocess.check_output):
    row = dict(run=run, uuid=uuid, utc=datetime.now(UTC).isoformat(), mono_ns=time.monotonic_ns())
    try:
        if not re.fullmatch("GPU-[0-9a-fA-F-]{36}", uuid):
            raise ValueError("missing device UUID")
        raw = query(
            [
                "nvidia-smi",
                "-i",
                uuid,
                "--query-gpu=" + ",".join(FIELDS.values()),
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        )
        for key, value in zip(FIELDS, raw.strip().split(","), strict=True):
            try:
                number = float(value)
                row[key] = number if math.isfinite(number) else None
            except ValueError:
                row[key] = None
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        row["error"] = type(exc).__name__
    return row


class BoardMonitor:
    def __init__(self, path, uuid, reader=sample):
        self.path = path
        self.uuid = uuid
        self.reader = reader
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.record)
        self.error = None

    def record(self):
        try:
            with (self.path / "gpu.jsonl").open("x", buffering=1) as f:
                while True:
                    start = time.monotonic()
                    print(json.dumps(self.reader(self.uuid, self.path.name)), file=f)
                    if self.stop.wait(max(0, 1 - (time.monotonic() - start))):
                        break
        except Exception as exc:
            self.error = exc

    def finish(self):
        self.stop.set()
        self.thread.join()
        if self.error:
            raise self.error
        rows = [json.loads(x) for x in (self.path / "gpu.jsonl").read_bytes().splitlines()]
        stats = {}
        for k in FIELDS:
            values = [r[k] for r in rows if r.get(k) is not None]
            stats[k] = dict(
                valid=len(values),
                mean=sum(values) / len(values) if values else None,
                peak=max(values, default=None),
            )
        return dict(
            scope="device",
            interval_s=1,
            samples=len(rows),
            first=rows[0]["utc"],
            last=rows[-1]["utc"],
            counters=stats,
        )
