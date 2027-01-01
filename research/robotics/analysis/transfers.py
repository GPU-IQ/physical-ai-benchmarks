import csv
import json
import statistics

rows = list(map(json.loads, (d / "transfer.jsonl").read_text().splitlines()))
assert sorted(n for n, _ in rows) == [1, 2, 4, 8, 12, 16, 20, 32, 40]
with (out / "transfer.csv").open("x", newline="") as f:
    w = csv.writer(f)
    w.writerow(["direction", "median_us_per_prediction"])
    for key in ("HtoD", "DtoH"):
        samples = [[t for name, t in events if key in name] for _, events in rows]
        assert all(samples)
        w.writerow([key, statistics.median(sum(s) / 4 for s in samples)])
