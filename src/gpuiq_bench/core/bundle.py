"""Local synthetic contract. Never promotes fixtures to measurements."""

import hashlib
import json
import platform
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import distributions
from time import monotonic_ns

from .manifest import GitInfo, validate_manifest
from .storage import reserve

FILES = {
    "manifest.json",
    "config.yaml",
    "requests.jsonl",
    "episodes.jsonl",
    "actions.jsonl",
    "telemetry.jsonl",
    "summary.json",
    "LIMITATIONS.md",
    "status.json",
}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ledger(run_id, clock):
    for i, outcome in enumerate(("ok", "timeout", "drop", "invalid", "late")):
        ids = dict(
            run=run_id, robot="fixture", episode="e1", request=str(i), chunk=str(i), synthetic=True
        )
        times = dict.fromkeys(
            ("scheduled", "submitted", "queued", "started", "finished", "received")
        )
        for key in times:
            if outcome == "drop" and key == "started" or outcome == "timeout" and key == "finished":
                break
            times[key] = clock()
        deadline = times["submitted"] + (0 if outcome in ("timeout", "late") else 10**12)
        yield (
            dict(ids, **times, deadline=deadline, outcome=outcome, host="local", cuda_ms=None),
            dict(
                ids,
                generated=0 if outcome in ("drop", "timeout") else 8,
                executed=8 if outcome == "ok" else 0,
                valid_on_time=8 if outcome == "ok" else 0,
            ),
        )


def smoke(root, run_id, clock=monotonic_ns, telemetry=lambda: {"gpu_watts": None}, dry=False):
    path = reserve(root, run_id, dry)
    if dry:
        return path

    def write(name, *rows):
        with (path / name).open("x", encoding="utf8") as stream:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream)

    try:
        config = dict(seed=7, clock="host-monotonic", unit="ns")
        limitation = "SYNTHETIC ONLY. No inference, simulator or measured performance."
        manifest = dict(
            schema_version="0.2.0",
            experiment_id=run_id,
            synthetic=True,
            timestamp_utc=datetime.now(UTC).isoformat(),
            profile="smoke",
            validation_status="synthetic-only",
            adapter="fixture",
            placement="cpu",
            execution=config,
            git=asdict(GitInfo.from_repo()),
            hardware=dict(cpu=platform.machine(), gpus=None),
            software=dict(
                python=platform.python_version(),
                packages={d.name: d.version for d in distributions()},
            ),
            model=dict(identifier="fixture", revision=None, sha256=None),
            dataset=dict(identifier="fixture", revision=None, license=None),
            known_limitations=[limitation],
        )
        if validate_manifest(manifest):
            raise ValueError("invalid manifest")
        write("manifest.json", manifest)
        write("config.yaml", config)
        (path / "LIMITATIONS.md").write_text(limitation)
        requests, actions = zip(*ledger(run_id, clock), strict=True)
        write("requests.jsonl", *requests)
        write("actions.jsonl", *actions)
        write(
            "episodes.jsonl",
            dict(
                run=run_id, robot="fixture", episode="e1", seed=7, synthetic=True, outcome="abort"
            ),
        )
        write("telemetry.jsonl", dict(telemetry(), timestamp_ns=clock(), synthetic=True))
        write("summary.json", dict(synthetic=True, measured=None, offered=len(requests)))
        write("status.json", "complete")
        write("checksums.json", {n: digest(path / n) for n in sorted(FILES)})
        verify(path)
    except BaseException:
        (path / "FAILED").touch()
        raise
    return path


def verify(path):
    def read(name):
        return json.loads((path / name).read_bytes())

    def rows(name):
        return [json.loads(x) for x in (path / name).read_bytes().splitlines()]

    if path.is_symlink() or {
        p.name for p in path.iterdir() if p.is_file() and not p.is_symlink()
    } != FILES | {"checksums.json"}:
        raise ValueError("incomplete or unexpected bundle")
    if read("checksums.json") != {n: digest(path / n) for n in FILES}:
        raise ValueError("checksum mismatch")
    m = read("manifest.json")
    if (
        validate_manifest(m)
        or m["experiment_id"] != path.name
        or m["execution"] != read("config.yaml")
    ):
        raise ValueError("manifest mismatch")
    events = rows("requests.jsonl")
    ticks = iter(
        v
        for e in events
        for k in ("scheduled", "submitted", "queued", "started", "finished", "received")
        if (v := e[k]) is not None
    )
    if list(zip(events, rows("actions.jsonl"), strict=True)) != list(
        ledger(path.name, lambda: next(ticks))
    ):
        raise ValueError("event mismatch")
    if (
        read("status.json") != "complete"
        or read("summary.json") != {"synthetic": True, "measured": None, "offered": 5}
        or not all(read(n)["synthetic"] for n in ("episodes.jsonl", "telemetry.jsonl"))
    ):
        raise ValueError("invalid synthetic record")
