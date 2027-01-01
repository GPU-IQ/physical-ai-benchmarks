"""Offline diagnostics. No confirmatory verdict without approved design."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .spatial import LOCK, control, finite

TASKS = json.loads(Path(__file__).with_name("tasks.json").read_bytes())
LIMITS = (0.01, 0.05)


def freeze(records):
    if not 100 <= len(records) <= 1000 or {r["task"] for r in records} != set(TASKS):
        raise ValueError("need all Spatial tasks and 100-1000 observations")
    if not {"contact", "gripper-transition"} <= {r["phase"] for r in records}:
        raise ValueError("missing transitions")
    ids = set()
    frozen = []
    for r in records:
        key = (r["robot"], r["episode"], r["request"])
        if key in ids or r["order"] != ["agentview", "wrist"]:
            raise ValueError("identity/order")
        ids.add(key)
        finite(r["state"], (8,))
        for view in r["order"]:
            img = finite(r[view], (256, 256, 3))
            if img.dtype.kind not in "iu" or img.min() < 0 or img.max() > 255:
                raise ValueError("RGB")
        frozen.append(
            json.dumps(r, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        )
    return frozen


def errors(delta):
    absolute = np.abs(delta)
    return dict(
        bias=delta.mean(axis=0).tolist(),
        mae=absolute.mean(axis=0).tolist(),
        maximum=absolute.max(axis=0).tolist(),
        horizon=absolute.mean(axis=1).tolist(),
        p99=float(np.quantile(absolute, 0.99)),
        peak=float(absolute.max()),
    )


def parity(ref, custom):
    for r in [ref, custom]:
        if (
            r["revision"] != LOCK["revision"]
            or r["stats"] != LOCK["files"]["dataset_statistics.json"]
        ):
            raise ValueError("wrong checkpoint/statistics")
        finite(r["state"], (8,))
        for name in ("normalized", "physical"):
            finite(r[name], (8, 7))
        if not np.array_equal(control(r["physical"])[:, 6], r["gripper"]):
            raise ValueError("sign")
    for k in ("key", "digest", "input_ids", "attention_mask", "pixel_values", "state", "gripper"):
        if not np.array_equal(ref[k], custom[k]):
            raise ValueError("mismatch: " + k)
    report = {}
    for k in ("normalized", "physical", "hidden"):
        if k == "hidden" and (k not in ref or k not in custom):
            report[k] = None
            continue
        a, b = np.asarray(ref[k], float), np.asarray(custom[k], float)
        if a.shape != b.shape or not np.isfinite(a - b).all():
            raise ValueError(k)
        report[k] = errors(b - a) if k != "hidden" else float(np.max(np.abs(b - a)))
    continuous = errors(
        np.asarray(custom["normalized"])[:, :6] - np.asarray(ref["normalized"])[:, :6]
    )
    report["within_debug_target"] = (
        continuous["p99"] <= LIMITS[0] and continuous["peak"] <= LIMITS[1]
    )
    return report


def replay(records, hf, custom):
    for data in freeze(records):
        row = json.loads(data)
        expected = [row[k] for k in ("robot", "episode", "request")]
        traces = [backend(data) for backend in (hf, custom)]
        for trace in traces:
            if trace["key"] != expected or trace["digest"] != hashlib.sha256(data).hexdigest():
                raise ValueError("cross-session response")
        yield parity(*traces)


def paired(rows):
    pairs = {}
    for row in rows:
        key = tuple(row[k] for k in ("task", "init", "seed"))
        arm = row["arm"]
        if row["delay_ms"] != 0 or arm not in ("hf", "custom") or arm in pairs.setdefault(key, {}):
            raise ValueError("delay, arm or duplicate")
        if row["outcome"] not in ("success", "failure", "abort"):
            raise ValueError("outcome")
        pairs[key][arm] = row
    if not pairs or any(len(v) != 2 for v in pairs.values()):
        raise ValueError("unpaired")
    excluded = {
        str(k): [r.get("exclude") for r in p.values()]
        for k, p in pairs.items()
        if any(r.get("exclude") for r in p.values())
    }

    def counts(keys):
        a, b = np.array(
            [[int(pairs[k][arm]["outcome"] == "success") for arm in ("hf", "custom")] for k in keys]
        ).T
        return dict(
            n=len(a),
            hf=int(a.sum()),
            custom=int(b.sum()),
            hf_only=int(sum(a > b)),
            custom_only=int(sum(b > a)),
            difference=float((b - a).mean()),
        )

    tasks = sorted({k[0] for k in pairs})
    seeds = sorted({k[2] for k in pairs})
    total = counts(pairs)
    q = (total["hf_only"] + total["custom_only"]) / len(pairs)
    lower = None
    # Crossed task/seed bootstrap, keeping all initial states together per cell.
    cells = [[k for k in pairs if k[0] == t and k[2] == s] for t in tasks for s in seeds]
    if len(tasks) > 1 and len(seeds) > 1 and len(set(map(len, cells))) == 1 and q > 0:
        grid = np.array([counts(c)["difference"] for c in cells]).reshape(len(tasks), len(seeds))
        rng = np.random.default_rng(7)
        sample = grid[
            rng.integers(len(tasks), size=(5000, len(tasks), 1)),
            rng.integers(len(seeds), size=(5000, 1, len(seeds))),
        ].mean(axis=(1, 2))
        if sample.std() > 0:
            lower = float(np.quantile(sample, 0.05))
    valid = [k for k in pairs if str(k) not in excluded]
    return dict(
        total=total,
        per_task={t: counts([k for k in pairs if k[0] == t]) for t in tasks},
        excluded=excluded,
        sensitivity=counts(valid) if valid else None,
        pilot_independent_n=math.ceil(q * (1.645 + 0.842) ** 2 / 0.02**2) if q else None,
        exploratory_lower95=lower,
        status="inconclusive",
    )


def freeze_corpus(records, path):
    """Create one immutable-input JSONL file in a fresh external directory."""
    from gpuiq_bench.core.storage import reserve

    data = freeze(records)
    dest = reserve(path.parent, path.name)
    payload = b"".join(line + b"\n" for line in data)
    (dest / "observations.jsonl").write_bytes(payload)
    lock = dict(sha256=hashlib.sha256(payload).hexdigest(), limits=LIMITS, count=len(data))
    (dest / "freeze.json").write_text(json.dumps(lock))
    return lock


def compare_corpus(path, expected_sha, hf, custom):
    payload = (path / "observations.jsonl").read_bytes()
    lock = json.loads((path / "freeze.json").read_bytes())
    if (
        hashlib.sha256(payload).hexdigest() != expected_sha
        or lock["sha256"] != expected_sha
        or tuple(lock["limits"]) != LIMITS
    ):
        raise ValueError("holdout or targets changed")
    return replay([json.loads(line) for line in payload.splitlines()], hf, custom)
