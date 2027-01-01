"""Read-only audit of native05 replay. Run from native05 or pass its path."""

from pathlib import Path
import random, json, sys, hashlib, subprocess

NS = 10**9
PHASES = ("aligned", "staggered", "random", "burst", "churn", "sustained")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def schedule(phase, sid, n, duration):
    require(phase in PHASES[:-1] and 0 <= sid < n and duration > 0, "invalid schedule")
    rng = random.Random(2310 + sid)
    t = q = 0
    while True:
        if phase == "burst":
            t = q // 8 * 2 * NS + q % 8 * 50_000_000
        elif phase != "random":
            t = q * 500_000_000 + (500_000_000 * sid // n if phase == "staggered" else 0)
        if t >= duration:
            return
        if not (phase == "churn" and sid % 2 and duration // 3 <= t < 2 * duration // 3):
            yield q, t
        if phase == "random":
            t += int(rng.expovariate(2) * NS)
        q += 1


def reconcile(rows, phase, sid, n, start, duration):
    plan = None if phase == "sustained" else list(schedule(phase, sid, n, duration))
    require(rows, "empty phase")
    last = start
    for idx, r in enumerate(rows):
        require(plan is None or idx < len(plan), "extra request")
        q, t = (idx, r["submitted"] - start) if plan is None else plan[idx]
        require(
            r["robot"] == f"s{sid}"
            and r["phase"] == phase
            and r["request"] == q
            and r["scheduled"] == start + t,
            "ID or timestamp mismatch",
        )
        require(
            last <= r["submitted"] <= r["received"] and r["scheduled"] <= r["submitted"],
            "clock order",
        )
        last = r["received"]
    tail = [] if plan is None else plan[len(rows) :]
    cutoff = bool(tail and last >= start + duration)
    return dict(
        planned=None if plan is None else len(plan),
        recorded=len(rows),
        cutoff=len(tail) if cutoff else 0,
        unknown=0 if cutoff else len(tail),
        first_absent=tail[0][0] if tail else None,
        last_delta_ms=(last - start - duration) / 1e6,
        after_end=sum(r["received"] >= start + duration for r in rows),
    )


def audit(root, idx):
    cases = json.loads((root / "cases.json").read_text())
    n = len(cases[idx][1])
    group = "baseline" if idx < 4 else "single" if idx < 12 else "dual"
    dirs = [p for p in (root / group).glob(f"{idx:02}-*") if (p / "verified").is_file()]
    require(len(dirs) == 1, "expected exactly one verified attempt")
    d = dirs[0]
    subprocess.run(["sha256sum", "--quiet", "-c", "checksums"], cwd=d, check=True)
    data = (d / "report.json").read_bytes()
    require(hashlib.sha256(data).hexdigest() == (d / "verified").read_text().strip(), "report hash")
    report = json.loads(data)
    totals = {p: [] for p in PHASES}
    for sid in range(n):
        lines = (d / f"s{sid}" / "load.jsonl").read_bytes()
        require(lines.endswith(b"\n"), "truncated log")
        rows = [json.loads(l) for l in lines.splitlines()]
        require(all(r["phase"] in PHASES for r in rows), "unknown phase")
        for p in PHASES:
            result = reconcile(
                [r for r in rows if r["phase"] == p],
                p,
                sid,
                n,
                int((d / (p + ".origin")).read_text()),
                (60 if idx < 4 else 240) * NS,
            )
            totals[p].append(result)
    for p, series in totals.items():
        require(sum(r["recorded"] for r in series) == report[p]["count"], "report count")
    return totals


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    subprocess.run(["sha256sum", "--quiet", "-c", "plan.sha256"], cwd=root, check=True)
    for idx in range(int(sys.argv[2]) if len(sys.argv) > 2 else 12):
        t = audit(root, idx)
        print(
            idx,
            [
                (
                    p,
                    sum(r["recorded"] for r in a),
                    sum(r["cutoff"] for r in a),
                    sum(r["unknown"] for r in a),
                )
                for p, a in t.items()
            ],
        )
        if idx == 10:
            print("burst details", t["burst"])
