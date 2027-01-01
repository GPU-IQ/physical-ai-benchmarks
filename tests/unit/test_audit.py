import hashlib
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PRIMARY, EDGE = json.loads((ROOT / "tests/audit.json").read_text()).values()


def verify(root, baseline):
    errors = []
    for name, (size, sha) in baseline["files"].items():
        path = root / name
        if not path.is_file() or any(p.is_symlink() for p in [path, *path.parents]):
            errors.append(name)
            continue
        data = path.read_bytes()
        if [len(data), hashlib.sha256(data).hexdigest()] != [size, sha]:
            errors.append(name)
    assert not errors, errors


def test_primary():
    verify(ROOT, PRIMARY)
    tasks = json.loads(next(ROOT.glob("results/track-a*/per_task_results.json")).read_bytes())[
        "tasks"
    ]
    for key, total in [("reference", 283), ("custom_vllm", 227)]:
        assert sum(t[key + "_successes"] for t in tasks) == total
        assert sum(t[key + "_trials"] for t in tasks) == 500
    log = next(ROOT.glob("results/historical/*run4*/*events.jsonl"))
    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    repeated = [r for r in rows if r["concurrency"] == 32]
    assert len(repeated) == 96
    assert len({(r["round"], r["latency_ms"]) for r in repeated}) == 3
    # Only round-level evidence. Never feed these rows to request quantiles.


def test_companion():
    if not os.getenv("EDGE_ROOT"):
        pytest.skip("companion unavailable: set EDGE_ROOT to byte-preserving checkout")
    root = Path(os.environ["EDGE_ROOT"])
    verify(root, EDGE)
    frames = json.loads((root / "results/inspection_results.json").read_bytes())["per_frame"]
    assert [
        sum((r["injected_anomaly"], r["flagged"]) == pair for r in frames)
        for pair in [(True, True), (False, True), (False, False), (True, False)]
    ] == [10, 11, 279, 0]


def test_tamper(tmp_path):
    name = next(iter(PRIMARY["files"]))
    p = tmp_path / name
    p.parent.mkdir(parents=True)
    baseline = {"files": {name: PRIMARY["files"][name]}}
    for data in [None, b"changed", b"x" * PRIMARY["files"][name][0]]:
        if data is not None:
            p.write_bytes(data)
        with pytest.raises(AssertionError):
            verify(tmp_path, baseline)
