"""Offline validation of the 20 Hz timing pilot."""

import csv, hashlib, json, sys, math
from pathlib import Path


def ticks(ms):
    if ms not in (0, 5, 10, 20, 40, 80, 150, 250):
        raise ValueError(ms)
    return (ms + 49) // 50


def validate(r):
    if abs(r["elapsed"] - r["waited"] * 0.05) > 1e-6 or not math.isfinite(r["elapsed"]):
        raise ValueError("Simulator did not advance as expected")
    for key in ("actions", "normalized"):
        if len(r[key]) != 8 or any(len(a) != 7 or not all(map(math.isfinite, a)) for a in r[key]):
            raise ValueError("Invalid chunk")
    if not r["sent"] <= r["start"] <= r["end"] <= r["received"]:
        raise ValueError("Clock order")


def main(root, dest):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert (
        root.resolve() not in dest.resolve().parents
        and Path(__file__).resolve().parents[2] not in dest.resolve().parents
    )
    assert (root / "verified").read_text().strip() == "complete"
    pins = {
        n: h for h, n in (line.split() for line in (root / "checksums").read_text().splitlines())
    }

    def read(name):
        key = name + ".jsonl"
        data = (root / key).read_bytes()
        assert hashlib.sha256(data).hexdigest() == pins[key]
        return list(map(json.loads, data.splitlines()))

    assert read("resources")
    pre = read("preflight")
    assert [r["waited"] for r in pre] == [0, 1, 5]
    for r in pre:
        validate(r)
    requests = iter(read("requests"))
    rows = read("summary")
    assert len(rows) == 80 and {(r["task"], r["delay"]) for r in rows} == {
        (i, j) for i in range(10) for j in (0, 5, 10, 20, 40, 80, 150, 250)
    }
    for i in range(10):
        assert len({r["initial"] for r in rows if r["task"] == i}) == 1
    for r in rows:
        assert r["seed"] == 7 and r["init"] == 5 and r["ticks"] == ticks(r["delay"])
        steps = idle = 0
        for j in range(r["chunks"]):
            a = next(requests)
            validate(a)
            assert (a["task"], a["delay"], a["chunk"]) == (r["task"], r["delay"], j)
            assert 0 <= a["waited"] <= r["ticks"] and 0 <= a["executed"] <= 8
            if j + 1 < r["chunks"]:
                assert a["waited"] == r["ticks"] and a["executed"] == 8
            idle += a["waited"]
            steps += a["waited"] + a["executed"]
        assert steps == r["steps"] <= 220 and idle == r["idle"] and (r["success"] or steps == 220)
    assert next(requests, None) is None
    with dest.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["requested_ms", "ticks", "episodes", "successes", "waiting_steps", "executed_steps"]
        )
        for ms in sorted({r["delay"] for r in rows}):
            g = [r for r in rows if r["delay"] == ms]
            w.writerow(
                [
                    ms,
                    ticks(ms),
                    len(g),
                    sum(r["success"] for r in g),
                    sum(r["idle"] for r in g),
                    sum(r["steps"] - r["idle"] for r in g),
                ]
            )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
