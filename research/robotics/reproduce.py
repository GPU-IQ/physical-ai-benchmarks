"""Offline reconstruction. Never runs a model or connects to a host."""

import argparse
import csv
import hashlib
import json
import runpy
from pathlib import Path

BASE = Path(__file__).resolve().parent
JOBS = {
    "shared01": "aggregate",
    "cpu01": "cpu",
    "fleet01": "fleet",
    "batch01": "parity",
    "queue01": "queue",
    "transfer01": "transfers",
}


def check(source, pins):
    for name, expected in pins.items():
        p = source / name
        if (
            p.is_symlink()
            or not p.is_file()
            or hashlib.sha256(p.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(f"missing or changed evidence: {p}")


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Private evidence root, optionally grouped into study folders"
    )
    parser.add_argument("output", type=Path, help="Fresh external folder")
    parser.add_argument("--only", choices=JOBS)
    opts = parser.parse_args()
    out = opts.output.resolve()
    if (
        BASE.parents[1] in out.parents
        or out == BASE.parents[1]
        or opts.root.resolve() in out.parents
    ):
        parser.error("Use an external output outside the checkout and evidence")
    pins = json.loads((BASE / "evidence.json").read_text())
    out.mkdir()
    for name, job in JOBS.items():
        if opts.only and name != opts.only:
            continue
        candidates = [
            p for pattern in (name, "*/" + name) for p in opts.root.glob(pattern) if p.is_dir()
        ]
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one {name} bundle")
        d = candidates[0]
        check(d, pins[name])
        runpy.run_path(str(BASE / "analysis" / (job + ".py")), init_globals=dict(d=d, out=out))
        print("Verified inputs and rebuilt", name)
    for p in sorted(out.glob("*.csv")):
        ref = BASE / "tables" / p.name
        if list(csv.reader(p.read_text().splitlines())) != list(
            csv.reader(ref.read_text().splitlines())
        ):
            raise ValueError(f"Table differs: {p.name}")
        print("Matched", p.name)
    (out / "COMPLETE").write_text(opts.only or "all six bundles")


if __name__ == "__main__":
    main()
