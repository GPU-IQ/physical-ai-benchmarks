import csv
import json

import numpy as np


def read(n):
    return [json.loads(x) for x in (d / (n + ".jsonl")).read_text().splitlines()]


s, r = read("summary"), read("requests")
assert len(s) == len(r) == 36 and (d / "verified").read_text().strip() == "complete"
groups = {}
for a, b in zip(s, r):
    assert all(b[key] == val for key, val in a.items())
    k, p, l, h = [a[x] for x in ["clients", "phase", "limit", "block"]]
    lat = []
    errors = []
    flips = 0
    keys = list(b["drops"])
    for items, start, end, m in b["batches"]:
        assert 0 < len(items) == len(m) <= l and a["start"] <= start <= end <= a["end"]
        for item, (e, ph, f) in zip(items, m):
            keys.append(item)
            assert item[2] <= start
            lat.append((end - item[2]) / 1e6)
            errors.append(e)
            flips += f
    assert sorted(keys) == sorted(
        [
            [
                i,
                t,
                a["start"] + 500000000 * t + (0 if p == "aligned" else i * 500000000 // k),
                (i * 31 + t + h * 30) % 132,
            ]
            for t in range(30)
            for i in range(k)
        ]
    )
    assert len(lat) == a["received"] and sum(x <= 150 for x in lat) == a["good"]
    groups.setdefault((k, p, l), []).append(
        (h, a["good"], len(lat), errors, flips, len(b["batches"]))
    )
assert len(groups) == 12
with (out / "queue.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        "robots schedule cap planned good late dropped good_pct mean_batch p99_abs max_abs flips".split()
    )
    for (k, p, l), g in sorted(groups.items()):
        h, good, n, e, flips, nb = zip(*g)
        assert sorted(h) == [0, 1, 2]
        z = np.concatenate(e)
        row = [
            k,
            p,
            l,
            k * 90,
            sum(good),
            sum(n) - sum(good),
            k * 90 - sum(n),
            round(sum(good) / (0.9 * k), 2),
            round(sum(n) / sum(nb), 2),
            np.percentile(z, 99),
            z.max(),
            sum(flips),
        ]
        w.writerow(row)
        print(*row)
