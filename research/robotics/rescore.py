"""Rescore recorded responses without changing the queue or running inference."""

import argparse
import csv
import json
from pathlib import Path

from reproduce import BASE, check


def score(record, deadline_ms):
    if deadline_ms <= 0:
        raise ValueError("Use a positive deadline")
    times = [end - item[2] for batch, _, end, _ in record["batches"] for item in batch]
    if (
        any(t < 0 for t in times)
        or len(times) != record["received"]
        or len(times) + len(record["drops"]) != record["planned"]
    ):
        raise ValueError("Invalid request accounting")
    good = sum(t <= deadline_ms * 1000000 for t in times)
    return good, len(times) - good, len(record["drops"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ms", type=int, nargs="+", default=[50, 100, 150, 200, 250, 500])
    a = parser.parse_args()
    if any(n <= 0 for n in a.ms):
        parser.error("Expected positive milliseconds")
    if (
        BASE.parents[1] in a.output.resolve().parents
        or a.bundle.resolve() in a.output.resolve().parents
    ):
        parser.error("Choose a new external output")
    check(a.bundle, json.loads((BASE / "evidence.json").read_text())["queue01"])
    records = list(map(json.loads, (a.bundle / "requests.jsonl").read_text().splitlines()))
    with a.output.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("robots schedule cap deadline_ms good late dropped".split())
        for k, p, l in sorted({(r["clients"], r["phase"], r["limit"]) for r in records}):
            group = [r for r in records if (r["clients"], r["phase"], r["limit"]) == (k, p, l)]
            for ms in sorted(set(a.ms)):
                totals = map(sum, zip(*(score(r, ms) for r in group)))
                writer.writerow([k, p, l, ms, *totals])


if __name__ == "__main__":
    main()
