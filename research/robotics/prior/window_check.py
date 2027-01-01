from pathlib import Path
import json

for d in sorted(Path("single").glob("*-0")):
    origin = int((d / "sustained.origin").read_text())
    rows = [
        json.loads(l)
        for f in d.glob("s*/load.jsonl")
        for l in f.read_text().splitlines()
        if '"sustained"' in l
    ]
    report = json.loads((d / "report.json").read_text())["sustained"]
    assert len(rows) == report["count"]
    print(
        d.name,
        len(rows),
        round(report["seconds"], 4),
        round(report["rps"], 4),
        round(report["latency_ms"]["p99"], 3),
        end=" ",
    )
    for seconds in [60, 120, 180, 240]:
        end = origin + seconds * 10**9
        lats = sorted((r["received"] - r["submitted"]) / 1e6 for r in rows if r["submitted"] < end)
        duration = max(
            seconds, max((r["received"] - origin) / 1e9 for r in rows if r["submitted"] < end)
        )
        print(round(len(lats) / duration, 4), round(lats[int(0.99 * (len(lats) - 1))], 3), end=" ")
    print()
